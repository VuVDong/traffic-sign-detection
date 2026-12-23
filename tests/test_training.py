"""Training safeguards and matched YOLO11n ablations, without running a trainer."""

import io
import json
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import train
from custom_losses import SmallSignDetectionLoss
from ultralytics.data.utils import check_det_dataset


def dry_run(*args):
    with patch.object(sys, "argv", ["train.py", "--dry-run", *args]), redirect_stdout(io.StringIO()) as out:
        train.main()
    return json.loads(out.getvalue().split("=" * 72)[-1])


class TrainingTests(unittest.TestCase):
    def test_transfer_does_not_cover_annotated_sign(self):
        import random
        import numpy as np
        from prepare_small_signs import overlaps, paste

        image = np.zeros((360, 640, 3), np.uint8)
        patch = np.full((110, 60, 3), 180, np.uint8)
        avoid = [(100, 100, 340, 220)]
        rect = paste(image, patch, avoid, random.Random(42), 53)
        self.assertFalse(overlaps(rect, avoid))
        self.assertLess(abs((rect[2] - rect[0]) / (rect[3] - rect[1]) - 1), .12)
        self.assertTrue(image.any())
        self.assertFalse(image[100:220, 100:340].any())
        self.assertIsNone(paste(image, patch, [(0, 0, 640, 360)], random.Random(42), 53))

    def test_matched_ablations(self):
        control = None
        for mode, alb, flip in (
            ("none", 1, 0), ("no_albumentations", 0, 0),
            ("with_fliplr", 1, 1), ("with_fliplr_no_albumentations", 0, 1),
        ):
            name = f"yolo11n_factorial_a{alb}_f{flip}"
            plan = dry_run(
                "--config", "configs/train.yaml", "--device", "0", "--model", "yolo11n",
                "--epochs", "50", "--optimizer", "AdamW", "--patience", "0", "--seed", "42",
                "--imgsz", "640", "--batch", "32", "--ablation", mode, "--exp-name", name,
            )
            self.assertEqual((plan.pop("name"), plan.pop("fliplr"), len(plan.pop("augmentations"))), (name, flip / 2, alb * 7))
            for key in ("save_dir", "ckpt_target_dir", "output_exists"):
                plan.pop(key)
            self.assertEqual(plan["optimizer"], "AdamW")
            control = control or plan
            self.assertEqual(plan, control)

    def test_dry_run_and_nwd(self):
        baseline = dry_run()
        self.assertEqual(baseline["fliplr"], 0)
        with patch("ultralytics.data.utils.check_font"):
            data = check_det_dataset(baseline["data"], autodownload=False)
        self.assertEqual(Path(data["train"]), Path(baseline["data"]).parent / "train/images")
        pa1 = dry_run("--arch-yaml", "configs/models/yolo26n_pa1_spd.yaml", "--custom-loss", "pa1")
        self.assertNotEqual(pa1["ckpt_target_dir"], baseline["ckpt_target_dir"])
        for extra, value in (([], 0.25), (["--nwd-weight", "0.5"], 0.5)):
            self.assertEqual(dry_run("--custom-loss", "sa_nwd", *extra)["loss_options"]["nwd_weight"], value)

    def test_resume(self):
        ckpt = {"epoch": 3, "optimizer": {"state": {}}, "train_args": {"epochs": 10, "fliplr": 0.5}}
        train.validate_resume(ckpt, 0.5)
        with self.assertRaisesRegex(ValueError, "fliplr"):
            train.validate_resume(ckpt, 0.0)
        for bad in ({"epoch": -1}, {"epoch": 9}, {"optimizer": None}):
            with self.assertRaisesRegex(ValueError, "resume"):
                train.validate_resume({**ckpt, **bad}, 0.5)

    def test_invalid_dry_run(self):
        with TemporaryDirectory() as tmp:
            arch = Path(tmp) / "broken.yaml"
            with self.assertRaises(FileNotFoundError):
                dry_run("--arch-yaml", str(arch))
            arch.write_text("nc: 82")
            with self.assertRaisesRegex(ValueError, "backbone"):
                dry_run("--arch-yaml", str(arch))
            with self.assertRaisesRegex(ValueError, "Invalid epochs"):
                dry_run("--epochs", "0")
            config = Path(tmp) / "unsafe.yaml"
            base = Path("configs/train.yaml").read_text(encoding="utf-8")
            config.write_text(base.replace("fliplr: 0.0", "fliplr: 0.4"), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "fliplr"):
                dry_run("--config", str(config))

    def test_raw_isolation_and_no_overwrite(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = dry_run("--project", tmp, "--ablation", "raw_data")
            self.assertFalse(Path(plan["data"]).exists())
            source = root / "source"
            source.mkdir()
            (source / "label.txt").write_text("original")
            out = root / "copy/data.yaml"
            train.build_raw_ablation_yaml(source, Path("data/processed/data.yaml"), out)
            (out.parent / "label.txt").write_text("changed")
            self.assertEqual((source / "label.txt").read_text(), "original")
            with self.assertRaises(FileExistsError):
                train.sync_checkpoints_to_ckpt(root, source)
            with self.assertRaisesRegex(ValueError, "raw data"):
                dry_run("--project", "data/raw")

    def test_validation_does_not_update_slide(self):
        loss = SmallSignDetectionLoss.__new__(SmallSignDetectionLoss)
        loss._slide_mu = 0.5
        with torch.inference_mode():
            loss._slide_weights(torch.tensor([0.9]))
        self.assertEqual(loss._slide_mu, 0.5)
        loss._slide_weights(torch.tensor([0.9]))
        self.assertAlmostEqual(loss._slide_mu, 0.54)
