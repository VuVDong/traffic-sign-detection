"""Export and quantize trained YOLO11 / YOLO26 checkpoints for CPU deployment.

Converts each trained PyTorch FP32 checkpoint (`ckpt/main/<model>_processed_640/best.pt`)
into 4 CPU-optimized formats under `ckpt/exported/<model>/`:
  1. ONNX FP32 (`<model>_fp32.onnx`) — simplified graph (onnxslim / layer fusion)
  2. OpenVINO FP16 (`openvino_fp16/<model>_fp16.xml`) — 16-bit compressed IR
  3. ONNX Runtime INT8 PTQ (`<model>_int8.onnx`) — QDQ static quantization
  4. OpenVINO INT8 PTQ (`openvino_int8/<model>_int8.xml`) — NNCF static PTQ
     (+ optional `--mixed-precision` fallback keeping Detection Head in FP16/FP32)

Calibration uses `data/processed/calib_images.txt` (400 unique paths inside train/images).

Example usage:
  .venv/Scripts/python.exe src/export_quantize.py
  .venv/Scripts/python.exe src/export_quantize.py --models yolo11n yolo26n --calib-count 400
  .venv/Scripts/python.exe src/export_quantize.py --models yolo11n yolo11s --mixed-precision
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
import time
from pathlib import Path, PureWindowsPath
from typing import Any

import cv2
import numpy as np

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
DEFAULT_MODELS = ("yolo11n", "yolo11s", "yolo26n", "yolo26s", "yolo26n_pa1v2_p2p5")
DEFAULT_MANIFEST = Path(__file__).resolve().parents[1] / "ckpt/exported/export_manifest.json"


def resolve_artifact_path(path: str | Path, manifest_path: Path = DEFAULT_MANIFEST) -> Path:
    """Resolve manifest-relative paths and relocate legacy absolute ckpt paths."""
    base = manifest_path.resolve().parent
    raw = str(path).replace("\\", "/")
    artifact = base / raw
    if "/ckpt/" in raw and (Path(raw).is_absolute() or PureWindowsPath(raw).is_absolute()):
        suffix = raw.rsplit("/ckpt/", 1)[1]
        local = base / suffix.removeprefix("exported/") if suffix.startswith("exported/") else base.parent / suffix
        if local.is_file() or not artifact.is_file():
            artifact = local
    if not artifact.is_file():
        raise FileNotFoundError(f"Missing artifact: {artifact}")
    if artifact.suffix.lower() == ".xml" and not artifact.with_suffix(".bin").is_file():
        raise FileNotFoundError(f"Missing OpenVINO weights: {artifact.with_suffix('.bin')}")
    return artifact.resolve()


def input_hw(imgsz):
    if type(imgsz) is int:
        imgsz = (imgsz, imgsz)
    if (not isinstance(imgsz, (list, tuple)) or len(imgsz) != 2
            or any(type(n) is not int or n <= 0 for n in imgsz)):
        raise ValueError("Expected a positive size or [height, width]")
    return tuple(imgsz)


def letterbox_bgr(img_bgr, imgsz, pad_value):
    """Share the exact resize and padding between calibration and deployment."""
    if (not isinstance(img_bgr, np.ndarray) or img_bgr.dtype != np.uint8 or img_bgr.ndim != 3
            or img_bgr.shape[2] != 3 or not img_bgr.size):
        raise ValueError("Expected a non-empty uint8 BGR frame of shape (height, width, 3)")
    height, width = input_hw(imgsz)
    h0, w0 = img_bgr.shape[:2]
    scale = min(height / h0, width / w0)
    new_w, new_h = max(1, round(w0 * scale)), max(1, round(h0 * scale))

    if (w0, h0) != (new_w, new_h):
        resized = cv2.resize(img_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    else:
        resized = img_bgr

    dw = (width - new_w) / 2.0
    dh = (height - new_h) / 2.0
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    padded = cv2.copyMakeBorder(
        resized,
        top,
        bottom,
        left,
        right,
        cv2.BORDER_CONSTANT,
        value=(pad_value, pad_value, pad_value),
    )

    return padded, scale, float(left), float(top)


def letterbox_rgb_nchw(
    img_path: Path,
    imgsz: int | tuple[int, int] = 640,
    pad_value: int = 114,
) -> tuple[np.ndarray, float, tuple[float, float], tuple[int, int]]:
    """Read and letterbox an image to NCHW float32 RGB in [0, 1]."""
    img_bgr = cv2.imread(str(img_path))
    if img_bgr is None:
        raise ValueError(f"Failed to read image: {img_path}")
    h0, w0 = img_bgr.shape[:2]
    padded, scale, left, top = letterbox_bgr(img_bgr, imgsz, pad_value)
    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    tensor = np.ascontiguousarray(rgb.transpose(2, 0, 1), dtype=np.float32) / 255.0
    return tensor[None, ...], scale, (left, top), (w0, h0)


def load_calib_images(calib_file: Path, max_count: int | None = None) -> list[Path]:
    """Validate distinct train-only calibration paths after resolving symlinks."""
    if not calib_file.exists():
        raise FileNotFoundError(f"Calibration file not found: {calib_file}")
    if max_count is not None and max_count <= 0:
        raise ValueError("Calibration count must be positive")
    base_dir = calib_file.resolve().parent
    train_dir = base_dir / "train" / "images"
    paths: list[Path] = []
    for raw_line in calib_file.read_text(encoding="utf-8-sig").splitlines():
        rel = raw_line.strip().replace("\\", "/")
        if not rel:
            continue
        full = (base_dir / rel).resolve()
        if not rel.startswith("train/images/") or full.parent != train_dir or ".." in Path(rel).parts:
            raise ValueError(f"Leakage guard triggered: calibration image must be from train/, got '{rel}'")
        if not full.is_file():
            raise FileNotFoundError(f"Missing calibration image: {full}")
        paths.append(full)

    if not paths:
        raise ValueError(f"No calibration images loaded from {calib_file}")
    if len(set(paths)) != len(paths):
        raise ValueError(f"Duplicate calibration images in {calib_file}")
    return paths[:max_count]


def file_size_mb(path: Path) -> float:
    """Return size in MiB, summing the OpenVINO .xml and .bin files."""
    total = path.stat().st_size
    if path.suffix.lower() == ".xml":
        total += path.with_suffix(".bin").stat().st_size
    return round(total / (1024**2), 2)


def export_onnx_fp32(pt_path: Path, out_onnx: Path, imgsz: int, opset: int) -> dict[str, Any]:
    """Export PyTorch .pt to simplified FP32 ONNX (batch=1, static shape)."""
    from ultralytics import YOLO
    import onnxruntime as ort

    out_onnx.parent.mkdir(parents=True, exist_ok=True)
    export_kwargs: dict[str, Any] = {
        "format": "onnx",
        "imgsz": imgsz,
        "batch": 1,
        "dynamic": False,
        "simplify": True,
        "opset": opset,
        "device": "cpu",
    }
    # Ultralytics writes its ONNX beside the checkpoint, so export from a temporary copy.
    with tempfile.TemporaryDirectory(dir=out_onnx.parent) as tmp:
        model = YOLO(shutil.copy2(pt_path, tmp))
        if hasattr(model.model.model[-1], "one2one_cv2"):
            export_kwargs["nms"] = False
        exported = Path(model.export(**export_kwargs))
        if not exported.is_file():
            raise RuntimeError(f"Ultralytics ONNX export did not create file: {exported}")
        exported.replace(out_onnx)

    sess = ort.InferenceSession(str(out_onnx), providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    out = sess.get_outputs()[0]
    out_shape = [int(d) if isinstance(d, int) else -1 for d in out.shape]
    # YOLO26 end2end exports [1, N, 6], YOLO11 exports [1, 4+nc, 8400].
    is_nms_free = len(out_shape) == 3 and out_shape[-1] == 6
    return {
        "path": str(out_onnx.resolve()),
        "size_mb": file_size_mb(out_onnx),
        "input_name": inp.name,
        "input_shape": [int(d) if isinstance(d, int) else -1 for d in inp.shape],
        "output_name": out.name,
        "output_shape": out_shape,
        "nms_free": is_nms_free,
    }


def export_openvino_fp16(onnx_fp32: Path, out_xml: Path) -> dict[str, Any]:
    """Convert FP32 ONNX graph directly to OpenVINO FP16 IR (.xml + .bin)."""
    import openvino as ov

    out_xml.parent.mkdir(parents=True, exist_ok=True)
    ov_model = ov.convert_model(str(onnx_fp32))
    ov.save_model(ov_model, str(out_xml), compress_to_fp16=True)
    return {
        "path": str(out_xml.resolve()),
        "size_mb": file_size_mb(out_xml),
    }


def quantize_onnx_int8(
    onnx_fp32: Path,
    out_onnx_int8: Path,
    input_name: str,
    calib_paths: list[Path],
    imgsz: int,
) -> dict[str, Any]:
    """Run ONNX Runtime QDQ static INT8 PTQ (quantizing Conv/MatMul/Gemm to preserve box decoding)."""
    from onnxruntime.quantization import (
        CalibrationDataReader,
        CalibrationMethod,
        QuantFormat,
        QuantType,
        quantize_static,
    )
    from onnxruntime.quantization.shape_inference import quant_pre_process

    class _TrafficSignCalibReader(CalibrationDataReader):
        def __init__(self) -> None:
            self._iter = iter(calib_paths)

        def get_next(self) -> dict[str, np.ndarray] | None:
            p = next(self._iter, None)
            if p is None:
                return None
            tensor, _, _, _ = letterbox_rgb_nchw(p, imgsz=imgsz)
            return {input_name: tensor}

        def rewind(self) -> None:
            self._iter = iter(calib_paths)

    out_onnx_int8.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp_dir:
        preproc_onnx = Path(tmp_dir) / "preproc.onnx"
        quant_pre_process(str(onnx_fp32), str(preproc_onnx), skip_symbolic_shape=False)
        quantize_static(
            model_input=str(preproc_onnx),
            model_output=str(out_onnx_int8),
            calibration_data_reader=_TrafficSignCalibReader(),
            quant_format=QuantFormat.QDQ,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
            per_channel=True,
            calibrate_method=CalibrationMethod.MinMax,
            op_types_to_quantize=["Conv", "MatMul", "Gemm"],
        )

    return {
        "path": str(out_onnx_int8.resolve()),
        "size_mb": file_size_mb(out_onnx_int8),
        "calib_images": len(calib_paths),
    }


def find_detection_head_ops(ov_model: Any) -> list[str]:
    """Collect OpenVINO op names belonging to the YOLO Detection Head (for Mixed Precision fallback)."""
    head_ops: list[str] = []
    for op in ov_model.get_ordered_ops():
        name = op.get_friendly_name()
        low = name.lower()
        if any(tok in low for tok in ("model.23", "model/23", "detect", "dfl", "one2one", "one2many")):
            head_ops.append(name)
    return head_ops


def quantize_openvino_int8(
    onnx_fp32: Path,
    out_xml: Path,
    input_name: str,
    calib_paths: list[Path],
    imgsz: int,
    mixed_precision: bool = False,
) -> dict[str, Any]:
    """Run OpenVINO NNCF static INT8 PTQ (MIXED preset for SiLU activations, optional head FP16/FP32 fallback)."""
    import nncf
    import openvino as ov

    out_xml.parent.mkdir(parents=True, exist_ok=True)
    ov_model = ov.convert_model(str(onnx_fp32))

    def _transform_fn(img_p: Path) -> dict[str, np.ndarray]:
        tensor, _, _, _ = letterbox_rgb_nchw(img_p, imgsz=imgsz)
        return {input_name: tensor}

    calib_dataset = nncf.Dataset(calib_paths, _transform_fn)
    ignored_scope = None
    ignored_count = 0
    if mixed_precision:
        head_ops = find_detection_head_ops(ov_model)
        if not head_ops:
            raise RuntimeError(
                f"Mixed precision requested for {onnx_fp32.name}, but no detection head ops matched."
            )
        ignored_scope = nncf.IgnoredScope(names=head_ops)
        ignored_count = len(head_ops)

    quantized = nncf.quantize(
        model=ov_model,
        calibration_dataset=calib_dataset,
        preset=nncf.QuantizationPreset.MIXED,
        subset_size=len(calib_paths),
        fast_bias_correction=True,
        ignored_scope=ignored_scope,
    )
    ov.save_model(quantized, str(out_xml))
    return {
        "path": str(out_xml.resolve()),
        "size_mb": file_size_mb(out_xml),
        "calib_images": len(calib_paths),
        "mixed_precision": mixed_precision,
        "ignored_head_ops": ignored_count,
    }


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    fa = a.astype(np.float64).ravel()
    fb = b.astype(np.float64).ravel()
    denom = float(np.linalg.norm(fa) * np.linalg.norm(fb))
    return float(np.dot(fa, fb) / denom) if denom > 0 else 0.0


def verify_exported_artifacts(
    artifacts: dict[str, dict[str, Any]],
    input_name: str,
    expected_shape: list[int],
    sample_img: Path,
    imgsz: int,
) -> dict[str, dict[str, Any]]:
    """Run 1-image CPU inference across all exported formats and verify shape, finiteness, and parity."""
    import onnxruntime as ort
    import openvino as ov

    tensor, _, _, _ = letterbox_rgb_nchw(sample_img, imgsz=imgsz)
    core = ov.Core()
    outputs: dict[str, np.ndarray] = {}
    checks: dict[str, dict[str, Any]] = {}

    for key, info in artifacts.items():
        if key == "pytorch_fp32":
            continue
        p = Path(info["path"])
        if p.suffix.lower() == ".onnx":
            sess = ort.InferenceSession(str(p), providers=["CPUExecutionProvider"])
            _ = sess.run(None, {input_name: tensor})[0]  # warmup
            t0 = time.perf_counter()
            out = sess.run(None, {input_name: tensor})[0]
            ms = (time.perf_counter() - t0) * 1000.0
        elif p.suffix.lower() == ".xml":
            compiled = core.compile_model(str(p), "CPU")
            _ = next(iter(compiled({input_name: tensor}).values()))  # warmup
            t0 = time.perf_counter()
            out = next(iter(compiled({input_name: tensor}).values()))
            ms = (time.perf_counter() - t0) * 1000.0
        else:
            continue

        shape = list(out.shape)
        finite = bool(np.isfinite(out).all())
        shape_ok = shape == expected_shape
        outputs[key] = out
        chk: dict[str, Any] = {
            "shape_ok": shape_ok,
            "finite": finite,
            "shape": shape,
            "single_run_ms": round(ms, 2),
        }
        if len(shape) == 3 and shape[-1] == 6:
            rows = out[0]
            keep = rows[:, 4] >= 0.25
            chk["dets_ge_025"] = int(keep.sum())
            chk["top_classes_ge_025"] = [int(c) for c in rows[keep, 5].tolist()[:10]]
        checks[key] = chk
        if not (shape_ok and finite):
            raise RuntimeError(f"Sanity check FAILED for {key} ({p}): shape={shape}, finite={finite}")

    ref = outputs.get("onnx_fp32")
    if ref is not None:
        for key, out in outputs.items():
            checks[key]["cosine_vs_onnx_fp32"] = round(_cosine_sim(ref, out), 5)
            checks[key]["max_abs_diff_vs_onnx_fp32"] = round(float(np.max(np.abs(ref - out))), 5)
    return checks


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export and quantize YOLO11/YOLO26 checkpoints for CPU.")
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(DEFAULT_MODELS),
        help="Model names to export (default: four main models and YOLO26n-P2P5)",
    )
    parser.add_argument("--ckpt-main-dir", type=Path, default=Path("ckpt/main"), help="Trained main checkpoints dir")
    parser.add_argument("--out-dir", type=Path, default=Path("ckpt/exported"), help="Export output root directory")
    parser.add_argument(
        "--calib-file",
        type=Path,
        default=Path("data/processed/calib_images.txt"),
        help="Train-only calibration image list",
    )
    parser.add_argument("--calib-count", type=int, default=400, help="Number of calibration images (default: 400)")
    parser.add_argument("--imgsz", type=int, default=640, help="Static input image size")
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset version")
    parser.add_argument(
        "--mixed-precision",
        action="store_true",
        help="Also export OpenVINO INT8 Mixed Precision (keeps Detection Head in FP16/FP32)",
    )
    parser.add_argument("--skip-existing", action="store_true", help="Skip formats whose output file already exists")
    parser.add_argument("--no-verify", action="store_true", help="Skip 1-image sanity inference check")
    args = parser.parse_args()
    if min(args.calib_count, args.imgsz, args.opset) <= 0:
        parser.error("calib-count, imgsz and opset must be positive")
    root = Path(__file__).resolve().parents[1]
    if any(args.out_dir.resolve().is_relative_to(p.resolve()) for p in
           (root / "data/raw", root / "ckpt/main", root / "ckpt/ablation", args.ckpt_main_dir)):
        parser.error("Export output cannot be inside raw data or training checkpoints")
    return args


def main() -> None:
    args = parse_args()
    calib_paths = load_calib_images(args.calib_file, max_count=args.calib_count)
    print(f"Loaded {len(calib_paths)} train-only calibration images from {args.calib_file}")

    manifest_path = args.out_dir / "export_manifest.json"
    manifest: dict[str, Any] = {}
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    for model_name in args.models:
        if not model_name or model_name in {".", ".."} or Path(model_name).name != model_name:
            raise ValueError(f"Invalid model name: {model_name!r}")
        candidates = (
            args.ckpt_main_dir / f"{model_name}_processed_640" / "best.pt",
            args.ckpt_main_dir / f"{model_name}_640" / "best.pt",
            args.ckpt_main_dir / model_name / "best.pt",
        )
        pt_path = next((p for p in candidates if p.is_file()), candidates[0])
        if not pt_path.is_file():
            raise FileNotFoundError(f"Trained checkpoint not found for '{model_name}': checked {[str(c) for c in candidates]}")

        model_out = args.out_dir / model_name
        if model_out.resolve().parent != args.out_dir.resolve():
            raise ValueError(f"Export target escapes --out-dir: {model_out}")
        entry = manifest.get(model_name, {})
        previous = entry.get("artifacts", {})
        if not args.skip_existing and (entry or (model_out.exists() and any(model_out.iterdir()))):
            raise FileExistsError(f"Existing export for {model_name}. Use --skip-existing or a new --out-dir.")
        if previous:
            if entry["imgsz"] != args.imgsz or entry["opset"] != args.opset or any(
                item.get("calib_images") not in (None, len(calib_paths)) for item in previous.values()
            ):
                raise ValueError(f"Export settings differ for {model_name}. Use a new --out-dir.")
            if resolve_artifact_path(previous["pytorch_fp32"]["path"], manifest_path) != pt_path.resolve():
                raise ValueError(f"Checkpoint differs for {model_name}. Use a new --out-dir.")
        model_out.mkdir(parents=True, exist_ok=True)
        pt_mb = file_size_mb(pt_path)

        print("\n" + "=" * 72)
        print(f"Model: {model_name} | Source: {pt_path} ({pt_mb:.2f} MiB)")
        print("=" * 72)

        t_start = time.perf_counter()
        onnx_fp32_path = model_out / f"{model_name}_fp32.onnx"
        ov_fp16_xml = model_out / "openvino_fp16" / f"{model_name}_fp16.xml"
        onnx_int8_path = model_out / f"{model_name}_int8.onnx"
        ov_int8_xml = model_out / "openvino_int8" / f"{model_name}_int8.xml"
        ov_mixed_xml = model_out / "openvino_int8_mixed" / f"{model_name}_int8_mixed.xml"
        for xml in (ov_fp16_xml, ov_int8_xml, ov_mixed_xml):
            if xml.parent.resolve().parent != model_out.resolve() or xml.is_file() != xml.with_suffix(".bin").is_file():
                raise ValueError(f"Unsafe or incomplete OpenVINO artifact: {xml}")
        expected = {"pytorch_fp32", "onnx_fp32", "openvino_fp16", "onnx_int8", "openvino_int8"}
        if args.mixed_precision:
            expected.add("openvino_int8_mixed")
        if expected <= previous.keys():
            try:
                existing = {k: {**v, "path": str(resolve_artifact_path(v["path"], manifest_path))}
                            for k, v in previous.items()}
            except FileNotFoundError:
                pass  # Resume the missing conversions below.
            else:
                if not args.no_verify:
                    verify_exported_artifacts(existing, entry["input_name"], entry["output_shape"], calib_paths[0], args.imgsz)
                print(f"[SKIP] Existing exports for {model_name} retained")
                continue

        # 1. ONNX FP32 (simplified)
        if args.skip_existing and onnx_fp32_path.exists():
            import onnxruntime as ort

            sess = ort.InferenceSession(str(onnx_fp32_path), providers=["CPUExecutionProvider"])
            inp, out = sess.get_inputs()[0], sess.get_outputs()[0]
            out_shape = [int(d) if isinstance(d, int) else -1 for d in out.shape]
            onnx_fp32_info = {
                "path": str(onnx_fp32_path.resolve()),
                "size_mb": file_size_mb(onnx_fp32_path),
                "input_name": inp.name,
                "input_shape": [int(d) if isinstance(d, int) else -1 for d in inp.shape],
                "output_name": out.name,
                "output_shape": out_shape,
                "nms_free": len(out_shape) == 3 and out_shape[-1] == 6,
            }
            print(f"[1/4] ONNX FP32 (skip existing): {onnx_fp32_info['size_mb']:.2f} MiB | out={out_shape}")
        else:
            print("[1/4] Exporting ONNX FP32 (onnxslim simplify)...")
            onnx_fp32_info = export_onnx_fp32(pt_path, onnx_fp32_path, imgsz=args.imgsz, opset=args.opset)
            print(
                f"      -> {onnx_fp32_path} ({onnx_fp32_info['size_mb']:.2f} MiB) | "
                f"out={onnx_fp32_info['output_shape']} | nms_free={onnx_fp32_info['nms_free']}"
            )

        input_name = onnx_fp32_info["input_name"]
        expected_shape = onnx_fp32_info["output_shape"]

        # 2. OpenVINO FP16
        if args.skip_existing and ov_fp16_xml.exists():
            ov_fp16_info = {"path": str(ov_fp16_xml.resolve()), "size_mb": file_size_mb(ov_fp16_xml)}
            print(f"[2/4] OpenVINO FP16 (skip existing): {ov_fp16_info['size_mb']:.2f} MiB")
        else:
            print("[2/4] Converting to OpenVINO FP16 IR...")
            ov_fp16_info = export_openvino_fp16(onnx_fp32_path, ov_fp16_xml)
            print(f"      -> {ov_fp16_xml} ({ov_fp16_info['size_mb']:.2f} MiB)")

        # 3. ONNX Runtime INT8 PTQ (QDQ)
        if args.skip_existing and onnx_int8_path.exists():
            onnx_int8_info = {
                "path": str(onnx_int8_path.resolve()),
                "size_mb": file_size_mb(onnx_int8_path),
                "calib_images": previous.get("onnx_int8", {}).get("calib_images"),
            }
            print(f"[3/4] ONNX INT8 QDQ (skip existing): {onnx_int8_info['size_mb']:.2f} MiB")
        else:
            print(f"[3/4] Quantizing ONNX Runtime INT8 QDQ ({len(calib_paths)} calib images)...")
            onnx_int8_info = quantize_onnx_int8(
                onnx_fp32_path, onnx_int8_path, input_name=input_name, calib_paths=calib_paths, imgsz=args.imgsz
            )
            print(f"      -> {onnx_int8_path} ({onnx_int8_info['size_mb']:.2f} MiB)")

        # 4. OpenVINO INT8 PTQ (NNCF)
        if args.skip_existing and ov_int8_xml.exists():
            ov_int8_info = {
                "path": str(ov_int8_xml.resolve()),
                "size_mb": file_size_mb(ov_int8_xml),
                "calib_images": previous.get("openvino_int8", {}).get("calib_images"),
                "mixed_precision": False,
                "ignored_head_ops": 0,
            }
            print(f"[4/4] OpenVINO INT8 NNCF (skip existing): {ov_int8_info['size_mb']:.2f} MiB")
        else:
            print(f"[4/4] Quantizing OpenVINO INT8 NNCF ({len(calib_paths)} calib images)...")
            ov_int8_info = quantize_openvino_int8(
                onnx_fp32_path,
                ov_int8_xml,
                input_name=input_name,
                calib_paths=calib_paths,
                imgsz=args.imgsz,
                mixed_precision=False,
            )
            print(f"      -> {ov_int8_xml} ({ov_int8_info['size_mb']:.2f} MiB)")

        artifacts: dict[str, dict[str, Any]] = {
            "pytorch_fp32": {"path": str(pt_path.resolve()), "size_mb": pt_mb},
            "onnx_fp32": onnx_fp32_info,
            "openvino_fp16": ov_fp16_info,
            "onnx_int8": onnx_int8_info,
            "openvino_int8": ov_int8_info,
        }

        # Optional 5. OpenVINO INT8 Mixed Precision (head kept in FP16/FP32)
        if args.skip_existing and ov_mixed_xml.is_file() and (args.mixed_precision or "openvino_int8_mixed" in previous):
            artifacts["openvino_int8_mixed"] = {
                **previous.get("openvino_int8_mixed", {}),
                "path": str(ov_mixed_xml.resolve()),
                "size_mb": file_size_mb(ov_mixed_xml),
                "mixed_precision": True,
            }
        elif args.mixed_precision or "openvino_int8_mixed" in previous:
            print(f"[OPT] Quantizing OpenVINO INT8 Mixed Precision ({len(calib_paths)} calib images)...")
            ov_mixed_info = quantize_openvino_int8(
                onnx_fp32_path,
                ov_mixed_xml,
                input_name=input_name,
                calib_paths=calib_paths,
                imgsz=args.imgsz,
                mixed_precision=True,
            )
            artifacts["openvino_int8_mixed"] = ov_mixed_info
            print(
                f"      -> {ov_mixed_xml} ({ov_mixed_info['size_mb']:.2f} MiB, "
                f"ignored {ov_mixed_info['ignored_head_ops']} head ops)"
            )

        sanity: dict[str, Any] = {}
        if not args.no_verify:
            print("[VERIFY] Running 1-image CPU inference parity check...")
            sanity = verify_exported_artifacts(
                artifacts=artifacts,
                input_name=input_name,
                expected_shape=expected_shape,
                sample_img=calib_paths[0],
                imgsz=args.imgsz,
            )
            for k, chk in sanity.items():
                print(
                    f"      {k:20s}: shape={chk['shape']} | finite={chk['finite']} | "
                    f"cos={chk.get('cosine_vs_onnx_fp32', 1.0):.5f} | 1-img={chk['single_run_ms']:.1f} ms"
                )

        for info in artifacts.values():
            if Path(info["path"]).drive == manifest_path.resolve().drive:
                info["path"] = Path(os.path.relpath(info["path"], manifest_path.parent)).as_posix()
        elapsed = round(time.perf_counter() - t_start, 2)
        manifest[model_name] = {
            "model": model_name,
            "imgsz": args.imgsz,
            "opset": args.opset,
            "nms_free": onnx_fp32_info["nms_free"],
            "input_name": input_name,
            "output_shape": expected_shape,
            "elapsed_sec": elapsed,
            "artifacts": artifacts,
            "sanity_check": sanity,
        }
        pending = manifest_path.with_suffix(".json.tmp")
        pending.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        pending.replace(manifest_path)
        print(f"[DONE] {model_name} exported in {elapsed:.1f}s -> {manifest_path}")


if __name__ == "__main__":
    main()
