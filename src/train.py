"""Training pipeline for Vietnam Traffic Sign Detection (YOLO11n/s vs YOLO26n/s).

Supports:
- RTX 3050 (6 GB VRAM) safe defaults (AMP FP16, nbs=64 gradient accumulation, per-model batch size)
- Mandatory fliplr=0.0 guard except for explicit horizontal-flip ablations
- Custom Albumentations 2.0 low-light/motion-blur/rain pipeline
- Tier-1 Data-Centric ablations (processed vs raw_data vs with_fliplr vs no_albumentations)
- Automatic post-training COCO + subset evaluation via src/evaluate.py (--eval-after)

Example usage:
  python src/train.py --model yolo11n
  python src/train.py --model yolo26s --epochs 100 --eval-after
  python src/train.py --model yolo11n --ablation with_fliplr --epochs 50
  python src/train.py --model yolo11n --epochs 1 --fraction 0.05 --exp-name smoke_11n
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch
import yaml

from augmentations import build_vietnam_road_augmentations
from custom_losses import build_small_sign_trainer

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
SUPPORTED_MODELS = ("yolo11n", "yolo11s", "yolo26n", "yolo26s")
FLIP_ABLATIONS = ("with_fliplr", "with_fliplr_no_albumentations")
ABLATION_MODES = ("none", "raw_data", "no_albumentations", *FLIP_ABLATIONS)
CUSTOM_LOSS_MODES = ("none", "pa1", "sa_nwd")


def load_yaml(path: Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_pretrained_weights(weights_spec: str) -> Path:
    """Resolve pretrained weights inside ckpt/pretrained/ (with fallback to project root)."""
    target = Path(weights_spec)
    if target.is_file():
        return target
    root_fallback = Path(target.name)
    if root_fallback.is_file():
        return root_fallback
    raise FileNotFoundError(f"Pretrained weights not found: {target}")


def resolve_ckpt_target_dir(ckpt_root: Path, ablation: str, exp_name: str) -> Path:
    """Return canonical checkpoint directory under ckpt/main/ or ckpt/ablation/."""
    group = "main" if ablation == "none" else "ablation"
    return ckpt_root / group / exp_name


def resolve_resume_checkpoint(resume_path: Path) -> Path:
    """Resolve --resume path whether given a .pt file or an experiment directory."""
    if resume_path.is_dir():
        for candidate in (
            resume_path / "last.pt",
            resume_path / "weights" / "last.pt",
            resume_path / "best.pt",
            resume_path / "weights" / "best.pt",
        ):
            if candidate.is_file():
                return candidate
        raise FileNotFoundError(f"No last.pt or best.pt found in resume directory: {resume_path}")
    if not resume_path.is_file() or resume_path.suffix.lower() != ".pt":
        raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")
    return resume_path


def validate_resume(ckpt: dict[str, Any], fliplr: float) -> dict[str, Any]:
    """Reject stripped checkpoints before Ultralytics can fall back to a new training run."""
    saved = ckpt.get("train_args", {})
    start_epoch = ckpt.get("epoch", -1) + 1
    if not 0 < start_epoch < saved.get("epochs", 0) or ckpt.get("optimizer") is None:
        raise ValueError("Cannot resume a finished or stripped checkpoint. Use an unfinished last.pt with optimizer state.")
    if saved.get("fliplr") != fliplr:
        raise ValueError(f"Resume checkpoint fliplr={saved.get('fliplr')} does not match requested fliplr={fliplr}")
    return saved


def sync_checkpoints_to_ckpt(save_dir: Path, ckpt_target_dir: Path) -> dict[str, str]:
    """Copy key artifacts (best.pt, last.pt, results.csv) into canonical ckpt/ directory."""
    ckpt_target_dir.mkdir(parents=True, exist_ok=False)
    copied: dict[str, str] = {}
    file_map = {
        "best_pt": save_dir / "weights" / "best.pt",
        "last_pt": save_dir / "weights" / "last.pt",
        "results_csv": save_dir / "results.csv",
    }
    for key, src in file_map.items():
        if src.exists():
            dst = ckpt_target_dir / src.name
            if src.resolve() != dst.resolve():
                shutil.copy2(src, dst)
            copied[key] = str(dst.resolve())
        else:
            copied[key] = ""
    return copied


def build_raw_ablation_yaml(raw_root: Path, processed_yaml: Path, out_yaml: Path) -> None:
    """Isolate label caches and any image repairs Ultralytics may write even with cache=False."""
    proc_cfg = load_yaml(processed_yaml)
    shutil.copytree(raw_root, out_yaml.parent, ignore=shutil.ignore_patterns("*.cache", "*.npy"))
    raw_cfg = {
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "nc": int(proc_cfg["nc"]),
        "names": proc_cfg["names"],
    }
    out_yaml.write_text(yaml.safe_dump(raw_cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train YOLO11n/s or YOLO26n/s on Vietnam Traffic Sign Detection dataset."
    )
    parser.add_argument("--model", choices=SUPPORTED_MODELS, help="Model variant (dry-run default: yolo26n)")
    parser.add_argument("--config", type=Path, default=Path("configs/train.yaml"), help="Training YAML config")
    parser.add_argument("--data", type=Path, default=None, help="Override data.yaml path")
    parser.add_argument(
        "--ablation",
        type=str,
        default="none",
        choices=ABLATION_MODES,
        help="Only explicit with_fliplr ablations enable horizontal flips",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Override epochs")
    parser.add_argument("--optimizer", help="Override optimizer, e.g. AdamW for matched ablations")
    parser.add_argument("--batch", type=int, default=None, help="Override batch size")
    parser.add_argument("--imgsz", type=int, default=None, help="Override input image size (default 640)")
    parser.add_argument("--workers", type=int, default=None, help="Override dataloader workers")
    parser.add_argument("--device", type=str, default=None, help="Device: '0' (GPU) or 'cpu'")
    parser.add_argument("--fraction", type=float, default=1.0, help="Dataset fraction (e.g. 0.05 for smoke test)")
    parser.add_argument("--patience", type=int, default=None, help="Early stopping patience")
    parser.add_argument("--seed", type=int, default=None, help="Random seed")
    parser.add_argument("--project", type=Path, default=Path("runs/train"), help="Ultralytics run directory (logs/plots)")
    parser.add_argument(
        "--ckpt-dir",
        type=Path,
        default=None,
        help="Canonical checkpoint root directory (default: from config, 'ckpt')",
    )
    parser.add_argument("--exp-name", type=str, default=None, help="Experiment run name")
    parser.add_argument("--arch-yaml", type=Path, default=None, help="Optional custom model YAML (e.g. PA1 SPD/P2)")
    parser.add_argument(
        "--custom-loss",
        type=str,
        default="none",
        choices=CUSTOM_LOSS_MODES,
        help="Loss mode: none (default), pa1 (uniform NWD+Slide+CB), sa_nwd (area-decayed NWD, native cls)",
    )
    parser.add_argument("--nwd-weight", type=float, help="NWD weight (default 0.5 for pa1, 0.25 for sa_nwd)")
    parser.add_argument("--cb-gamma", type=float, default=0.20, help="Smooth inverse-power gamma for class weights (0 disables)")
    parser.add_argument("--resume", type=Path, default=None, help="Path to last.pt or checkpoint dir to resume training")
    parser.add_argument("--eval-after", action="store_true", help="Run src/evaluate.py on the processed test split after training")
    parser.add_argument("--dry-run", action="store_true", help="Print resolved config without training")
    args = parser.parse_args()
    if args.model is None:
        if not args.dry_run:
            parser.error("--model is required for training")
        args.model = "yolo26n"
    if args.nwd_weight is None:
        args.nwd_weight = 0.25 if args.custom_loss == "sa_nwd" else 0.5
    if not 0 <= args.nwd_weight <= 1 or not math.isfinite(args.cb_gamma) or args.cb_gamma < 0:
        parser.error("--nwd-weight must be in [0, 1] and --cb-gamma must be finite and nonnegative")
    if args.ablation == "raw_data" and args.data:
        parser.error("--data cannot override the isolated raw_data ablation")
    if args.resume and args.arch_yaml:
        parser.error("--resume uses the checkpoint architecture, omit --arch-yaml")
    if not 0 < args.fraction <= 1:
        parser.error("--fraction must be in (0, 1]")
    return args


def main() -> None:
    torch.multiprocessing.freeze_support()
    args = parse_args()
    cfg = load_yaml(args.config)

    train_cfg = cfg["training"]
    aug_cfg = cfg["augmentation"]
    ds_cfg = cfg["dataset"]
    profile = cfg["model_profiles"][args.model]

    # Resolve device
    if args.device is not None:
        device = args.device
    else:
        device = "0" if torch.cuda.is_available() else "cpu"

    # Resolve augmentation rules with strict fliplr=0.0 guard
    fliplr = float(aug_cfg["fliplr"])
    use_alb = bool(aug_cfg.get("use_albumentations", True))
    if args.ablation in FLIP_ABLATIONS:
        fliplr = 0.5
    elif fliplr != 0.0:
        raise ValueError(f"Safety guard: fliplr={fliplr} is forbidden outside explicit with_fliplr ablations")
    if args.ablation in ("raw_data", "no_albumentations", "with_fliplr_no_albumentations"):
        use_alb = False

    alb_transforms = build_vietnam_road_augmentations(enabled=use_alb)

    if args.arch_yaml is not None:
        architecture = load_yaml(args.arch_yaml)
        if not isinstance(architecture, dict) or not all(architecture.get(k) for k in ("backbone", "head")):
            raise ValueError(f"Missing backbone or head in architecture: {args.arch_yaml}")
    if args.resume:
        from ultralytics import YOLO

        init_weights = resolve_resume_checkpoint(args.resume).resolve()
        model = YOLO(str(init_weights))
        saved = validate_resume(model.ckpt, fliplr)
        train_cfg = {**train_cfg, **saved}
        aug_cfg = {**aug_cfg, **saved}
        if args.epochs is not None and args.epochs != saved["epochs"]:
            raise ValueError("--resume preserves the original epoch schedule")
        if args.optimizer and args.optimizer != saved["optimizer"]:
            raise ValueError("--resume preserves the original optimizer")
        if args.seed is not None and args.seed != saved["seed"]:
            raise ValueError("--resume preserves the original seed")
        if args.batch is None:
            args.batch = saved["batch"]
        args.fraction = saved["fraction"]
    else:
        init_weights = resolve_pretrained_weights(profile["weights"])

    epochs = int(args.epochs if args.epochs is not None else train_cfg["epochs"])
    batch = int(args.batch if args.batch is not None else profile["batch"])
    imgsz = int(args.imgsz if args.imgsz is not None else train_cfg["imgsz"])
    workers = int(args.workers if args.workers is not None else train_cfg["workers"])
    patience = int(args.patience if args.patience is not None else train_cfg["patience"])
    seed = int(args.seed if args.seed is not None else train_cfg["seed"])
    if epochs < 1 or imgsz < 1 or (batch < 1 and batch != -1) or workers < 0 or patience < 0:
        raise ValueError("Invalid epochs, imgsz, batch, workers or patience")

    model_name = args.arch_yaml.stem if args.arch_yaml else args.model
    if args.custom_loss != "none":
        model_name += f"_{args.custom_loss}"
    suffix = "processed" if args.ablation == "none" else f"ablation_{args.ablation}"
    exp_name = args.exp_name or f"{model_name}_{suffix}_{imgsz}"
    if Path(exp_name).name != exp_name or exp_name in (".", ".."):
        raise ValueError("--exp-name must be a single directory name")
    run_dir = (args.project / exp_name).resolve()
    ckpt_root = args.ckpt_dir or Path(cfg.get("checkpoints", {}).get("root", "ckpt"))
    ckpt_target_dir = resolve_ckpt_target_dir(ckpt_root, args.ablation, exp_name).resolve()
    raw_root = Path(ds_cfg["raw_root"]).resolve()
    protected = (raw_root, (Path(__file__).resolve().parents[1] / "data/raw").resolve())
    for dest in (run_dir, ckpt_target_dir):
        if any(dest.is_relative_to(root) for root in protected):
            raise ValueError(f"Training output cannot be inside raw data: {dest}")
        if dest.exists() and not args.dry_run:
            raise FileExistsError(f"Output already exists: {dest}. Choose a new --exp-name.")

    processed_yaml = Path(ds_cfg["data_yaml"]).resolve()
    data_yaml = (args.data or processed_yaml).resolve()
    dataset = load_yaml(data_yaml)
    relative_root = dataset.get("path") and not Path(dataset["path"]).is_absolute()
    if args.ablation == "raw_data":
        data_yaml = run_dir / "raw_data" / "data.yaml"
        dataset_root = raw_root
    else:
        dataset_root = (data_yaml.parent / (dataset.get("path") or ".")).resolve()
        if relative_root:
            # Ultralytics resolves an explicit relative root against CWD or its datasets directory.
            data_yaml = run_dir / "data.yaml"
    for split in ("train", "val"):
        images = dataset_root / (f"{split}/images" if args.ablation == "raw_data" else dataset[split])
        for folder in (images, images.parent / "labels"):
            if not folder.is_dir():
                raise FileNotFoundError(f"Missing {split} directory: {folder}")
            if args.ablation != "raw_data" and any(folder.resolve().is_relative_to(root) for root in protected):
                raise ValueError(f"Use --ablation raw_data for an isolated copy of {folder}")

    train_kwargs: dict[str, Any] = {
        "data": str(data_yaml),
        "imgsz": imgsz,
        "epochs": epochs,
        "batch": batch,
        "nbs": int(train_cfg["nbs"]),
        "patience": patience,
        "seed": seed,
        "deterministic": bool(train_cfg["deterministic"]),
        "amp": bool(train_cfg["amp"]),
        "cos_lr": bool(train_cfg["cos_lr"]),
        "optimizer": args.optimizer or str(train_cfg["optimizer"]),
        "cache": train_cfg["cache"],
        "workers": workers,
        "device": device,
        "fraction": float(args.fraction),
        "project": str(args.project.resolve()),
        "name": exp_name,
        "save_dir": str(run_dir),
        "exist_ok": False,
        "save_period": int(train_cfg["save_period"]),
        "plots": bool(train_cfg["plots"]),
        "val": bool(train_cfg["val"]),
        # Augmentation parameters
        "fliplr": fliplr,
        "flipud": float(aug_cfg["flipud"]),
        "mosaic": float(aug_cfg["mosaic"]),
        "close_mosaic": min(int(aug_cfg["close_mosaic"]), max(0, epochs - 1)),
        "scale": float(aug_cfg["scale"]),
        "translate": float(aug_cfg["translate"]),
        "degrees": float(aug_cfg["degrees"]),
        "shear": float(aug_cfg["shear"]),
        "perspective": float(aug_cfg["perspective"]),
        "mixup": float(aug_cfg["mixup"]),
        "copy_paste": float(aug_cfg["copy_paste"]),
        "hsv_h": float(aug_cfg["hsv_h"]),
        "hsv_s": float(aug_cfg["hsv_s"]),
        "hsv_v": float(aug_cfg["hsv_v"]),
        "erasing": float(aug_cfg["erasing"]),
        "augmentations": alb_transforms,
    }
    for key in ("lr0", "warmup_epochs", "warmup_bias_lr"):
        if key in train_cfg:
            value = float(train_cfg[key])
            if not math.isfinite(value) or value < 0 or (key == "lr0" and value == 0):
                raise ValueError(f"Invalid {key}")
            train_kwargs[key] = value

    print("=" * 72)
    print(f"Experiment : {exp_name}")
    print(f"Model      : {args.model} ({init_weights})")
    if args.arch_yaml is not None:
        print(f"Arch YAML  : {args.arch_yaml.resolve()}")
    loss_options = {}
    if args.custom_loss == "pa1":
        loss_options = {"nwd_weight": args.nwd_weight, "cb_gamma": args.cb_gamma}
    elif args.custom_loss == "sa_nwd":
        loss_options = dict(nwd_weight=args.nwd_weight, nwd_c=6.0, use_slide=False, cb_gamma=0.0, scale_aware=True)
    print(f"Loss Mode  : {args.custom_loss} {loss_options}")
    print(f"Ablation   : {args.ablation}")
    print(f"Data YAML  : {data_yaml}")
    print(f"Run Dir    : {(args.project / exp_name).resolve()}")
    print(f"Ckpt Dir   : {ckpt_target_dir.resolve()}")
    print(f"Device     : {device} | CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        print(f"GPU        : {props.name} ({props.total_memory / 1024**3:.2f} GB VRAM)")
    print(f"Schedule   : epochs={epochs}, imgsz={imgsz}, batch={batch} (nbs={train_kwargs['nbs']}), fraction={args.fraction}")
    print(f"Augment    : fliplr={fliplr}, mosaic={train_kwargs['mosaic']}, scale={train_kwargs['scale']}, "
          f"mixup={train_kwargs['mixup']}, albumentations={len(alb_transforms)} transforms")
    print("=" * 72)

    if args.dry_run:
        printable = {
            "init_weights": str(init_weights),
            "arch_yaml": str(args.arch_yaml.resolve()) if args.arch_yaml is not None else None,
            "custom_loss": args.custom_loss,
            "loss_options": loss_options,
            "output_exists": run_dir.exists() or ckpt_target_dir.exists(),
            "ckpt_target_dir": str(ckpt_target_dir.resolve()),
            **train_kwargs,
        }
        print(json.dumps(printable, indent=2, ensure_ascii=False, default=str))
        return

    from ultralytics import YOLO

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    run_dir.mkdir(parents=True, exist_ok=False)
    if args.ablation == "raw_data":
        build_raw_ablation_yaml(raw_root, processed_yaml, data_yaml)
    elif relative_root:
        dataset["path"] = str(dataset_root)
        data_yaml.write_text(yaml.safe_dump(dataset, allow_unicode=True), encoding="utf-8")
    custom_trainer = build_small_sign_trainer(data_yaml, **loss_options) if loss_options else None

    if args.resume:
        train_kwargs["resume"] = str(init_weights)
    elif args.arch_yaml is not None:
        model = YOLO(str(args.arch_yaml.resolve()))
        train_kwargs["pretrained"] = str(init_weights.resolve())
    else:
        model = YOLO(str(init_weights))
    t0 = time.perf_counter()
    results = model.train(trainer=custom_trainer, **train_kwargs)
    save_dir = Path(model.trainer.save_dir)

    elapsed_sec = time.perf_counter() - t0
    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated() / (1024**2)) if torch.cuda.is_available() else 0.0
    )

    best_pt = save_dir / "weights" / "best.pt"
    last_pt = save_dir / "weights" / "last.pt"
    synced_ckpt = sync_checkpoints_to_ckpt(save_dir, ckpt_target_dir)
    ckpt_best_pt = Path(synced_ckpt["best_pt"]) if synced_ckpt.get("best_pt") else best_pt

    val_metrics: dict[str, float] = {}
    if results is not None and hasattr(results, "results_dict"):
        val_metrics = {k: float(v) for k, v in results.results_dict.items()}

    meta = {
        "exp_name": exp_name,
        "model": args.model,
        "arch_yaml": str(args.arch_yaml.resolve()) if args.arch_yaml is not None else "",
        "custom_loss": args.custom_loss,
        "loss_options": loss_options,
        "weights_init": str(init_weights),
        "ablation": args.ablation,
        "data_yaml": str(data_yaml),
        "save_dir": str(save_dir),
        "best_weights": str(best_pt) if best_pt.exists() else "",
        "last_weights": str(last_pt) if last_pt.exists() else "",
        "ckpt_dir": str(ckpt_target_dir.resolve()),
        "ckpt_best_weights": synced_ckpt.get("best_pt", ""),
        "ckpt_last_weights": synced_ckpt.get("last_pt", ""),
        "elapsed_seconds": round(elapsed_sec, 2),
        "peak_gpu_vram_mb": round(peak_vram_mb, 1),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "hyperparams": vars(model.trainer.args),
        "optimizer": type(model.trainer.optimizer).__name__,
        "final_val_metrics": val_metrics,
    }
    meta_json = json.dumps(meta, indent=2, ensure_ascii=False, default=str)
    meta_path = save_dir / "run_meta.json"
    meta_path.write_text(meta_json, encoding="utf-8")
    ckpt_meta_path = ckpt_target_dir / "run_meta.json"
    ckpt_meta_path.write_text(meta_json, encoding="utf-8")

    print(f"\n[DONE] Training finished in {elapsed_sec/60:.2f} min | Peak VRAM: {peak_vram_mb:.1f} MiB")
    print(f"[DONE] Run weights : {best_pt}")
    print(f"[DONE] Ckpt weights: {ckpt_best_pt}")
    print(f"[DONE] Metadata    : {ckpt_meta_path}")

    if args.eval_after and ckpt_best_pt.exists():
        if args.ablation == "raw_data":
            print("[WARN] Raw training overlaps processed test. Treat results only as a contaminated control.")
        print("\n[EVAL] Launching processed test evaluation via src/evaluate.py...")
        eval_cmd = [
            sys.executable,
            str(Path(__file__).parent / "evaluate.py"),
            "--weights",
            str(ckpt_best_pt),
            "--data",
            str(processed_yaml if args.ablation == "raw_data" else data_yaml),
            "--split",
            "test",
            "--exp-name",
            exp_name,
            "--imgsz",
            str(imgsz),
            "--device",
            str(device),
        ]
        subprocess.run(eval_cmd, check=True)


if __name__ == "__main__":
    main()
