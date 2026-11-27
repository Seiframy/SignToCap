import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import torch
from torch import nn
from transformers import MT5Config, MT5ForConditionalGeneration

from phase6_data import check_plan, prepare, write_rows
from phase6_train import Recipe, augment, configure, optimize
from phase6_storage import LIMIT, archive_reader, fetch_member, members_for, reserve
from pose_data import save_track


class Phase6Tests(unittest.TestCase):
    def test_storage_reservation_and_filtered_zip_extraction(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            archive_path = directory / "archive.zip"
            with ZipFile(archive_path, "w") as archive:
                archive.writestr("nested/selected.mp4", b"selected")
                archive.writestr("nested/other.mp4", b"other")
            with self.assertRaisesRegex(ValueError, "budget"):
                reserve(directory / "new", LIMIT, directory)
            with self.assertRaisesRegex(ValueError, "inside"):
                reserve(directory.parent / "outside", 1, directory)
            with self.assertRaisesRegex(ValueError, "RunPod"):
                archive_reader(SimpleNamespace(output=directory, storage_root=directory))
            with ZipFile(archive_path) as archive:
                entries = members_for(archive, {"selected.mp4"})
                with self.assertRaisesRegex(ValueError, "requested"):
                    members_for(archive, {"missing.mp4"})
                target = directory / "source.mp4"
                fetch_member(archive, entries["selected.mp4"], target)
                self.assertEqual(target.read_bytes(), b"selected")

    def test_portable_plan_and_overlap_rejection(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            manifests = {name: directory / f"{name}.jsonl" for name in ("train", "diagnostic", "final")}
            ids = [f"source{i:05d}_0-1-rgb_front" for i in range(4)]
            labels = {}
            for i, clip in enumerate(ids):
                save_track(directory / f"{clip}.npz", np.full((24, 1, 133, 2), i / 10),
                           np.ones((24, 1, 133)), 24)
                labels[clip] = dict(start=0., end=1., reference="Hello.")

            def row(index, split):
                clip = ids[index]
                return dict(id=clip, pose=f"{clip}.npz", **labels[clip],
                            dataset_split=split, split=split, origin="fresh")

            write_rows(manifests["train"], [row(0, "train"), row(1, "train")])
            write_rows(manifests["diagnostic"], [row(2, "diagnostic")])
            write_rows(manifests["final"], [row(3, "test")])
            csv_path = directory / "annotations.csv"
            csv_path.write_text("fixture", encoding="utf-8")
            args = SimpleNamespace(**manifests, train_csv=csv_path, test_csv=csv_path,
                                   output=directory / "plan", signers=None, seen=[manifests["diagnostic"]],
                                   seed=42, train_limit=8, validation_limit=8, per_source=8, origin="fresh",
                                   extra_train=[], extra_final=[], storage_root=directory)
            with patch("phase6_data.annotations", side_effect=[{k: labels[k] for k in ids[:2]}, {ids[3]: labels[ids[3]]}]):
                prepare(args)
            result = check_plan(args.output, timings=True)
            self.assertEqual([len(v) for v in result.values()], [1, 1, 1, 1])
            args.output = directory / "rejected"
            args.signers = directory / "signers.json"
            args.signers.write_text(json.dumps({k.split("_")[0]: "shared" for k in ids}), encoding="utf-8")
            with patch("phase6_data.annotations", side_effect=[{k: labels[k] for k in ids[:2]}, {ids[3]: labels[ids[3]]}]):
                with self.assertRaisesRegex(ValueError, "previously evaluated"):
                    prepare(args)

    def test_fresh_augmentation_preserves_anchors_and_masks(self):
        points, scores = np.ones((2, 1, 133, 2)), np.ones((2, 1, 133))
        new_points, new_scores = augment(points, scores, np.random.default_rng(8), .002, 1)
        for anchor in (0, 53, 91, 112):
            np.testing.assert_array_equal(new_points[:, :, anchor], points[:, :, anchor])
        self.assertTrue((new_scores[:, :, 92:112] == 0).all())
        self.assertTrue((scores == 1).all())

    def test_lora_identity_and_gradient(self):
        model = nn.Module()
        model.mt5_model = MT5ForConditionalGeneration(MT5Config(vocab_size=32, d_model=16, d_kv=4,
            num_heads=2, d_ff=32, num_layers=1, num_decoder_layers=12,
            decoder_start_token_id=0, dropout_rate=0)).eval()
        inputs = dict(input_ids=torch.tensor([[1, 2, 3]]), labels=torch.tensor([[3, 2, 1]]))
        baseline = model.mt5_model(**inputs).logits.detach()
        params = configure(model, "lora", training=True)
        self.assertEqual(len(params), 48)
        output = model.mt5_model(**inputs)
        torch.testing.assert_close(output.logits, baseline)
        output.loss.backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in params.values()))
        self.assertFalse(model.mt5_model.shared.weight.requires_grad)

    def test_resume_recovers_last_committed_step_and_pending_validation(self):
        recipe = Recipe("projection", 3, 2, 1, 3, .01, 0., 0., 42)
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)

            def run(name, resume=False, interrupt=False):
                weight = nn.Parameter(torch.tensor(1.))
                return optimize({"weight": weight}, recipe, lambda *_: weight.square(),
                                lambda _: None if interrupt else float(weight.detach().square()),
                                directory / name, {"same": True}, math.inf, resume)

            interrupted = run("resume.pt", interrupt=True)
            self.assertTrue(interrupted["pending_validation"])
            resumed = run("resume.pt", resume=True)
            full = run("full.pt")
            self.assertEqual(resumed["step"], 3)
            self.assertEqual(resumed["best_step"], full["best_step"])
            torch.testing.assert_close(resumed["adapter"]["weight"], full["adapter"]["weight"])
