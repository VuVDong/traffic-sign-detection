"""Export a new 82-class CPU candidate under runs/generalization, keeping all previous exports."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import torch

WORK = Path(__file__).resolve().parent
ROOT = WORK.parents[1]
sys.path.insert(0, str(ROOT / "src"))
from export_quantize import (export_onnx_fp32, export_openvino_fp16, file_size_mb, load_calib_images,
                             quantize_openvino_int8, verify_exported_artifacts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("sha256")
    parser.add_argument("name")
    parser.add_argument("--shape", type=int, nargs=2, default=[640, 640], metavar=("HEIGHT", "WIDTH"))
    args = parser.parse_args()
    pt = args.checkpoint.resolve(strict=True)
    if (not pt.is_relative_to(WORK) or pt.suffix != ".pt"
            or hashlib.sha256(pt.read_bytes()).hexdigest() != args.sha256):
        parser.error("Expected a verified local candidate checkpoint")
    if not args.name.isidentifier() or any(n < 32 or n % 32 for n in args.shape):
        parser.error("Use a model identifier and two positive multiples of 32")
    out = WORK / "export" / args.name
    if not out.resolve().is_relative_to(WORK):
        parser.error("Invalid output path")
    calib = load_calib_images(ROOT / "data/processed/calib_images.txt", 400)
    assert len(calib) == 400
    torch.set_num_threads(5)
    out.mkdir(parents=True, exist_ok=False)
    onnx = out / "model.onnx"
    fp32 = export_onnx_fp32(pt, onnx, tuple(args.shape), 17)
    assert fp32["input_shape"] == [1, 3, *args.shape] and fp32["nms_free"]
    name = fp32["input_name"]
    fp16 = export_openvino_fp16(onnx, out / "fp16.xml")
    int8 = quantize_openvino_int8(onnx, out / "int8.xml", name, calib, tuple(args.shape))
    artifacts = dict(pytorch_fp32=dict(path=str(pt), size_mb=file_size_mb(pt)), onnx_fp32=fp32,
                     openvino_fp16=fp16, openvino_int8=int8)
    checks = verify_exported_artifacts(artifacts, name, fp32["output_shape"], calib[0], tuple(args.shape))
    for item in artifacts.values():
        item["path"] = Path(os.path.relpath(item["path"], out)).as_posix()
    entry = dict(model=args.name, imgsz=args.shape, opset=17, nms_free=True, input_name=name,
                 output_shape=fp32["output_shape"], artifacts=artifacts, sanity_check=checks,
                 source_sha256=args.sha256)
    with (out / "export_manifest.json").open("x", encoding="utf-8") as f:
        json.dump({args.name: entry}, f, indent=2)
    print("Exported", args.name, args.shape, int8["size_mb"], checks["openvino_int8"])


if __name__ == "__main__":
    main()
