"""Single-device Phase 6 memory planning with native BF16."""
from dataclasses import asdict, dataclass

GIB = 1024**3


@dataclass(frozen=True)
class Profile:
    name: str
    nominal_gib: int
    minimum_free_gib: int


PROFILES = {
    "H100": Profile("H100 80 GB", 80, 20),
    "A100-80": Profile("A100 80 GB", 80, 20),
    "A100-40": Profile("A100 40 GB", 40, 18),
    "L40S": Profile("L40S 48 GB", 48, 18),
    "4090": Profile("RTX 4090 24 GB", 24, 15),
    "L4": Profile("L4 24 GB", 24, 15),
}


def plan_device(name, total, free, capability, bf16, batch_size=1, physical=None, checkpointing="auto",
                evaluation=False):
    model = name.upper().split()
    key = next((token for token in ("H100", "L40S", "4090", "L4") if token in model), None)
    if "A100" in name.upper() and "80GB" in name.upper().replace(" ", ""):
        key = "A100-80"
    elif "A100" in name.upper() and "40GB" in name.upper().replace(" ", ""):
        key = "A100-40"
    if key is None or "MIG" in model:
        raise RuntimeError(f"Unsupported or partitioned CUDA device: {name}")
    profile = PROFILES[key]
    if total < (profile.nominal_gib - 5) * GIB:
        raise RuntimeError(f"Expected one full {profile.name} device")
    if capability[0] < 8 or not bf16:
        raise RuntimeError("This device and PyTorch installation must support native CUDA BF16")
    if batch_size < 1 or physical is not None and not 1 <= physical <= batch_size:
        raise ValueError("Physical batch size must be between one and the requested batch size")
    use_checkpointing = checkpointing == "on" or checkpointing == "auto" and free < 32 * GIB
    if physical is None:
        physical = min(batch_size, 2 if free >= 36 * GIB else 1)
    minimum = 8 if evaluation else profile.minimum_free_gib + 6 * (physical - 1)
    if not evaluation and not use_checkpointing and free < 32 * GIB:
        minimum += 4
    if free < minimum * GIB:
        raise RuntimeError(f"{name} has {free / GIB:.1f} GiB free; Phase 6 preflight requires {minimum} GiB. "
                           "Use a smaller physical batch or enable activation checkpointing if applicable.")
    return dict(profile=asdict(profile), device=name, total_gib=round(total / GIB, 2), free_gib=round(free / GIB, 2),
                minimum_free_gib=minimum, precision="bf16", batch_size=batch_size, physical_batch_size=physical,
                activation_checkpointing=use_checkpointing)


def preflight(batch_size=1, physical=None, checkpointing="auto", evaluation=False):
    import torch

    if torch.cuda.device_count() != 1:
        raise RuntimeError("Phase 6 requires exactly one visible CUDA GPU")
    free, total = torch.cuda.mem_get_info()
    return plan_device(torch.cuda.get_device_name(), total, free, torch.cuda.get_device_capability(),
                       torch.cuda.is_bf16_supported(), batch_size, physical, checkpointing, evaluation)
