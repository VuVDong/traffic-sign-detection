"""Export a fixed road band for a development-only comparison with full frames."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import torch

from export_cpu import (ROOT, WORK, export_onnx_fp32, load_calib_images, quantize_openvino_int8,
                        verify_exported_artifacts)

NAME = "pa1_e6_band"
SHAPE = (352, 960)


def band(frame):
    h = frame.shape[0]
    top = round(0.15 * h)
    bottom = round(0.80 * h)
    if bottom <= top:
        raise ValueError("Invalid frame height")
    return frame[top:bottom], top


def main():
    src = WORK / "p2p5_epoch6.pt"
    baseline = json.loads((WORK / "video_selected.json").read_text(encoding="utf8"))["video_selected"]
    digest = hashlib.sha256(src.read_bytes()).hexdigest()
    if digest != baseline["source_sha256"]:
        raise ValueError("Unexpected PA1 checkpoint")
    inputs = load_calib_images(ROOT / "data/processed/calib_images.txt")
    assert len(inputs) == 400
    out = WORK / "export" / NAME
    out.mkdir(exist_ok=False)
    torch.set_num_threads(5)
    model = out / "model.onnx"
    fp32 = export_onnx_fp32(src, model, SHAPE, 17)
    assert fp32["input_shape"] == [1, 3, *SHAPE] and fp32["nms_free"]
    key = fp32["input_name"]
    with TemporaryDirectory(dir=out) as tmp:
        crops = []
        for i, path in enumerate(inputs):
            frame = cv2.imread(str(path))
            if frame is None:
                raise ValueError(path)
            image, _ = band(frame)
            crop = Path(tmp) / f"{i}.png"
            if not cv2.imwrite(str(crop), image):
                raise OSError(crop)
            crops.append(crop)
        art = quantize_openvino_int8(model, out / "int8.xml", key, crops, SHAPE)
        checks = verify_exported_artifacts({"onnx_fp32": fp32, "openvino_int8": art}, key,
                                            fp32["output_shape"], crops[0], SHAPE)
    old = baseline["artifacts"]["openvino_int8"]
    xml = Path(art["path"])
    for ext in ("xml", "bin"):
        art[f"path_{ext}_sha256"] = hashlib.sha256(xml.with_suffix("." + ext).read_bytes()).hexdigest()
    art["path"] = xml.name
    entry = dict(model=NAME, imgsz=SHAPE, input_name=key, output_shape=fp32["output_shape"],
                 nms_free=True, artifacts={"openvino_int8": art}, source_sha256=digest,
                 confidence=baseline["confidence"], sanity_check=checks, crop_fraction=[0.15, 0.80])
    assert old["calib_images"] == art["calib_images"]
    with (out / "export_manifest.json").open("x", encoding="utf8") as f:
        json.dump({NAME:entry}, f, indent=2)
    print(checks)


if __name__ == "__main__":
    main()
