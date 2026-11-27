"""Train and resume a separate Uni-Sign projection or decoder cross-attention adapter."""
from contextlib import nullcontext
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import random
import re
from time import monotonic

import numpy as np
import torch
from torch import nn
from torch.nn.functional import linear

from phase5_compare import CHECKPOINT, CHECKPOINT_HASH, Translator, load_track, termination
from phase6_data import check_plan, digest
from phase6_storage import reserve

TARGET = re.compile(r"decoder\.block\.\d+\.layer\.1\.EncDecAttention\.[qv]")


class LowRankLinear(nn.Module):
    def __init__(self, base, rank=8, alpha=16):
        super().__init__()
        self.base = base
        self.scale = alpha / rank
        self.down = nn.Parameter(torch.empty(rank, base.in_features, device=base.weight.device))
        self.up = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device))
        nn.init.kaiming_uniform_(self.down, a=math.sqrt(5))

    def forward(self, inputs):
        original = self.base(inputs)
        update = linear(linear(inputs.to(self.down.dtype), self.down), self.up)
        return original + update.to(original.dtype) * self.scale


def configure(model, method, training):
    model.requires_grad_(False)
    if method == "projection":
        if training:
            model.pose_proj.float()
        model.pose_proj.requires_grad_(True)
    else:
        layers = [(name, layer) for name, layer in model.mt5_model.named_modules() if TARGET.fullmatch(name)]
        if len(layers) != 24 or not all(isinstance(layer, nn.Linear) for _, layer in layers):
            raise ValueError("Expected 24 mT5 decoder cross-attention q/v linear layers")
        for name, layer in layers:
            parent, attr = name.rsplit(".", 1)
            setattr(model.mt5_model.get_submodule(parent), attr, LowRankLinear(layer))
    return {name: value for name, value in model.named_parameters() if value.requires_grad}


def restore(params, weights):
    if set(params) != set(weights):
        raise ValueError("Adapter parameter layout mismatch")
    with torch.no_grad():
        for name, value in params.items():
            weight = weights[name]
            if weight.shape != value.shape or not torch.isfinite(weight).all():
                raise ValueError(f"Invalid adapter parameter {name}")
            value.copy_(weight)


def snapshot(params):
    return {name: p.detach().to("cpu", copy=True) for name, p in params.items()}


def augment(points, scores, rng, noise, missing):
    if not noise and not missing:
        return points, scores
    points, scores = points.copy(), scores.copy()
    # Leave wrist/face anchors and the torso bounding box intact.
    for start, end in ((92, 112), (113, 133)):
        coords, conf = points[:, :, start:end], scores[:, :, start:end]
        observed = conf > .3
        coords[observed] += rng.normal(0, noise, size=(int(observed.sum()), 2)).astype(coords.dtype)
        drop = observed & (rng.random(conf.shape) < missing)
        conf[drop] = 0
        coords[drop] = 0
    return points, scores


def model_for(work, device):
    checkpoint = work / "assets" / CHECKPOINT
    if digest(checkpoint) != CHECKPOINT_HASH:
        raise ValueError("Expected the original pinned checkpoint")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    torch.set_num_threads(4)
    return Translator(work / "Uni-Sign", work / "assets/mt5-base", checkpoint, device=device)


@dataclass(frozen=True)
class Recipe:
    method: str
    steps: int
    accumulation: int
    validate_every: int
    patience: int
    lr: float
    noise: float
    missing: float
    seed: int


def save_state(path, state):
    pending = path.with_suffix(".partial")
    with pending.open("wb") as handle:
        torch.save(state, handle)
        handle.flush()
        os.fsync(handle.fileno())
    pending.replace(path)


def optimize(params, recipe, loss, validate, path, identity, deadline, resume):
    optimizer = torch.optim.AdamW(params.values(), lr=recipe.lr, weight_decay=.01)
    warmup = min(max(1, recipe.steps // 10), 10)

    def rate(step):
        if step < warmup:
            return (step + 1) / warmup
        return max(.1, (recipe.steps - step) / max(1, recipe.steps - warmup))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, rate)
    state = dict(identity=identity, step=0, best_loss=math.inf, best=None, stale=0, best_step=None)
    if resume:
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["identity"] != identity:
            raise ValueError("Resume needs the same data, original checkpoint and recipe")
        restore(params, state["adapter"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        if state["pending_validation"] and not validate_step(state, validate, deadline, path):
            return state
    elif path.exists():
        raise FileExistsError("Use --resume or a new checkpoint path")

    for step in range(state["step"] + 1, recipe.steps + 1):
        if state["stale"] >= recipe.patience:
            break
        optimizer.zero_grad(set_to_none=True)
        for micro in range(recipe.accumulation):
            if monotonic() >= deadline:
                return state
            value = loss(step, micro)
            if not torch.isfinite(value):
                raise RuntimeError("Nonfinite training loss")
            (value / recipe.accumulation).backward()
        torch.nn.utils.clip_grad_norm_(params.values(), 1, error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        state.update(step=step, adapter=snapshot(params), optimizer=optimizer.state_dict(),
                     scheduler=scheduler.state_dict())
        # Persist the completed update even if validation runs out of time.
        pending_validation = step % recipe.validate_every == 0 or step == recipe.steps
        state["pending_validation"] = pending_validation
        save_state(path, state)
        if pending_validation and not validate_step(state, validate, deadline, path):
            break
    return state


def validate_step(state, validate, deadline, path):
    value = validate(deadline)
    if value is None:
        return False
    if not math.isfinite(value):
        raise RuntimeError("Nonfinite validation loss")
    if value < state["best_loss"]:
        state.update(best=state["adapter"], best_loss=value, stale=0, best_step=state["step"])
    else:
        state["stale"] += 1
    state["pending_validation"] = False
    save_state(path, state)
    print(json.dumps(dict(step=state["step"], validation_loss=value, best_step=state["best_step"])), flush=True)
    return True


def train(args):
    deadline = monotonic() + args.seconds
    reserve(args.state, 64_000_000, args.storage_root)
    plan = check_plan(args.plan)
    if len(plan["train"]) < 32 or len(plan["validation"]) < 8:
        raise ValueError("Stage at least 32 training and eight validation clips for Phase 6")
    recipe = Recipe(args.method, args.steps, args.accumulation, args.validate_every, args.patience,
                    args.lr, args.noise, args.missing, args.seed)
    identity = dict(base=CHECKPOINT_HASH, data=digest(args.plan / "plan.json"), recipe=asdict(recipe),
                    format=1, torch=str(torch.__version__))
    args.state.parent.mkdir(parents=True, exist_ok=True)
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Training requires one BF16-capable CUDA GPU")
    torch.manual_seed(recipe.seed)
    translator = model_for(args.work, "cuda")
    params = configure(translator.model, recipe.method, training=True)
    torch.cuda.reset_peak_memory_stats()

    def forward(row, seed=None):
        points, scores, _ = load_track(args.plan / row["pose"])
        if seed is not None:
            points, scores = augment(points, scores, np.random.default_rng(seed), recipe.noise, recipe.missing)
        source = translator.source(points, scores)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return translator.model(source, {"gt_sentence": [row["reference"]]})["loss"]

    def loss(step, micro):
        index = (step - 1) * recipe.accumulation + micro
        epoch, position = divmod(index, len(plan["train"]))
        if position == 0 or not order:
            order[:] = random.Random(recipe.seed + epoch).sample(plan["train"], len(plan["train"]))
        return forward(order[position], (recipe.seed << 32) + index)

    def validate(expires):
        values = []
        with torch.no_grad():
            for row in plan["validation"]:
                if monotonic() >= expires:
                    return None
                values.append(float(forward(row)))
        return sum(values) / len(values)

    order = []
    state = optimize(params, recipe, loss, validate, args.state, identity, deadline, args.resume)
    print(json.dumps(dict(step=state["step"], best_step=state["best_step"], **translator.memory())), flush=True)


def evaluate(args):
    from phase5_metrics import score

    plan = check_plan(args.plan)
    state = torch.load(args.state, map_location="cpu", weights_only=True)
    if (state["identity"]["base"] != CHECKPOINT_HASH or state["identity"]["data"] != digest(args.plan / "plan.json")
            or state["best"] is None):
        raise ValueError("Evaluation needs a validated checkpoint for this immutable plan")
    if args.output.exists():
        raise FileExistsError(args.output)
    reserve(args.output, 1_048_576 + sum(len(row["reference"].encode("utf-8")) * 6 + 8192
                                        for row in plan[args.split]), args.storage_root)
    model = model_for(args.work, args.device)
    results = {}
    for name in ("base", "adapter"):
        if name == "adapter":
            params = configure(model.model, state["identity"]["recipe"]["method"], training=False)
            restore(params, state["best"])
        if args.device == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        clips = []
        for i, row in enumerate(plan[args.split]):
            points, scores, fps = load_track(args.plan / row["pose"])
            if i == 0:
                model.translate(points[:8], scores[:8], tokens=8)
            text, ids, timing = model.translate(points, scores)
            clips.append(dict(id=row["id"], reference=row["reference"], caption=text, frames=len(points),
                              fps=fps, model_ms=timing["work_ms"], **timing,
                              **termination(ids, model.model.mt5_tokenizer.eos_token_id, 48)))
        results[name] = dict(clips=clips, memory=model.memory() if args.device == "cuda" else None)
    report = dict(split=args.split, device=args.device, best_step=state["best_step"], conditions=results)
    report["scores"] = score(report)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def export_adapter(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    reserve(args.output, 8_000_000, args.storage_root)
    state = torch.load(args.state, map_location="cpu", weights_only=True)
    if state["identity"]["base"] != CHECKPOINT_HASH or state["best"] is None:
        raise ValueError("Expected validated adapter weights for the pinned checkpoint")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_state(args.output, {key: state[key] for key in ("identity", "best_step", "best")})
