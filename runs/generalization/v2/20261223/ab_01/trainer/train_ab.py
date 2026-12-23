"""Fine-tune one isolated PA1 variant. The launcher owns GPU allocation and the shared deadline."""
import argparse
import hashlib
import io
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

os.environ.update(YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false", NO_ALBUMENTATIONS_UPDATE="1",
                  WANDB_MODE="disabled", COMET_MODE="DISABLED")
if "--check" in sys.argv:
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import torch
import ultralytics
import yaml
from ultralytics import YOLO
from ultralytics.data import utils as data_utils
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.utils import callbacks

sys.path.append(str(Path(__file__).resolve().parents[2] / "small_signs"))
from gated_p2 import GatedP2, install

SHA = "c369b61e6bb1b0349c3c7aed12c97e12f7764e59dfd696db70309e1318751400"
NAMES_SHA = "7cc5fbe0377869e17ce81764c19833813ca30957d467645f4e7ac909141cff65"
OPTIONS = dict(imgsz=640, epochs=20, patience=8, batch=8, nbs=64, workers=3, seed=42,
               deterministic=True, optimizer="AdamW", lr0=.00015, cos_lr=True,
               warmup_epochs=1, warmup_bias_lr=0., mosaic=.35, close_mosaic=4,
               scale=.32, mixup=0., perspective=.00015, translate=.1, degrees=5., shear=1.,
               hsv_h=.015, hsv_s=.5, hsv_v=.4, fliplr=0., flipud=0., copy_paste=0.,
               cache=False, plots=False, save=True, save_period=5, val=True, amp=False)


class PA1Trainer(DetectionTrainer):
    gated = False

    def get_model(self, cfg=None, weights=None, verbose=True):
        if weights is None:
            raise ValueError("PA1 checkpoint required")
        model = super().get_model(cfg=cfg, weights=weights, verbose=verbose)
        model.load_state_dict(weights.state_dict(), strict=True)
        if self.gated:
            # Keep both runs on the same RNG stream despite Conv2d initialization.
            with torch.random.fork_rng(devices=[]):
                install(model)
        return model

    def build_optimizer(self, model, *args, **kwargs):
        opt = super().build_optimizer(model, *args, **kwargs)
        if self.gated:
            gate = model.model[18]
            params = {id(p) for group in opt.param_groups for p in group["params"]}
            if not isinstance(gate, GatedP2) or not all(p.requires_grad and id(p) in params for p in gate.parameters()):
                raise RuntimeError("GatedP2 missing from optimizer")
        return opt


class GatedTrainer(PA1Trainer):
    gated = True


def check(weights):
    torch.set_num_threads(2)
    torch.manual_seed(42)
    source = YOLO(weights).model.cpu().float().eval()
    x = torch.rand(1, 3, 640, 640)
    with torch.no_grad():
        ref = source(x)[0]
    for trainer_cls in (PA1Trainer, GatedTrainer):
        trainer = trainer_cls.__new__(trainer_cls)
        trainer.args = SimpleNamespace(**OPTIONS)
        trainer.data = dict(nc=82, channels=3, names=source.names)
        net = trainer.get_model(source.yaml, source, verbose=False).eval()
        opt = trainer.build_optimizer(net, name=OPTIONS["optimizer"], lr=OPTIONS["lr0"])
        assert isinstance(opt, torch.optim.AdamW)
        with torch.no_grad():
            torch.testing.assert_close(net(x)[0], ref, rtol=0, atol=0)
        if trainer.gated:
            gate = net.model[18]
            raw = net(x)[1]["one2many"]["scores"]
            raw[:, :, :100].square().mean().backward()
            assert all(torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0 for p in gate.parameters())
            with torch.no_grad():
                gate.score.weight[0, 0, 0, 0] = .5
        buffer = io.BytesIO()
        torch.save({"model": net}, buffer)
        buffer.seek(0)
        restored = torch.load(buffer, map_location="cpu", weights_only=False)["model"]
        with torch.no_grad():
            torch.testing.assert_close(restored(x)[0], net(x)[0], rtol=0, atol=0)
        print("PASS", trainer_cls.__name__, sum(p.numel() for p in net.parameters()), "parameters")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--variant", choices=["A", "B"])
    parser.add_argument("--data", type=Path)
    parser.add_argument("--run", type=Path)
    args = parser.parse_args()
    weights = args.weights.resolve(strict=True)
    if weights.suffix != ".pt" or hashlib.sha256(weights.read_bytes()).hexdigest() != SHA:
        parser.error("Expected the locked PA1 epoch 6 checkpoint")
    print("torch", torch.__version__, "ultralytics", ultralytics.__version__, "init", SHA, flush=True)
    callbacks.add_integration_callbacks = lambda instance: None
    data_utils.check_font = lambda *args, **kwargs: None
    if args.check:
        check(weights)
        return
    if not (args.variant and args.data and args.run):
        parser.error("Training requires --variant, --data and --run")
    data = args.data.resolve(strict=True)
    cfg = yaml.safe_load(data.read_text(encoding="utf-8-sig"))
    root = Path(cfg["path"])
    names = cfg["names"]
    if isinstance(names, list):
        names = dict(enumerate(names))
    if (not root.is_absolute() or cfg.get("nc") != 82 or "download" in cfg
            or hashlib.sha256(json.dumps(names, sort_keys=True).encode()).hexdigest() != NAMES_SHA):
        parser.error("Expected local dataset with the original 82 class IDs")
    for split in ("train", "val"):
        if cfg[split] != split + "/images":
            parser.error("Unexpected dataset layout")
        for part in ("images", "labels"):
            folder = root / split / part
            if not folder.is_dir() or not folder.resolve().is_relative_to(root.resolve()):
                parser.error(f"Missing or external directory: {folder}")
    run = args.run.resolve()
    if run.is_relative_to(root.resolve()) or run.exists():
        parser.error("Output must be a fresh directory outside the dataset")
    if not torch.cuda.is_available() or "RTX 4090" not in torch.cuda.get_device_name(0):
        parser.error("Expected an allocated RTX 4090")
    run.mkdir(parents=True, exist_ok=False)
    trainer = PA1Trainer if args.variant == "A" else GatedTrainer
    print("Variant", args.variant, "output", run, flush=True)
    trainer(overrides=dict(model=str(weights), data=str(data), device=0, project=str(run.parent),
                           name=run.name, exist_ok=True, **OPTIONS)).train()
    for name in ("best.pt", "last.pt"):
        path = run / "weights" / name
        print(name, hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
