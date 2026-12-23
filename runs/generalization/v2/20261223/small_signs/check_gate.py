"""Verify the prototype on synthetic input, without touching any training or evaluation images."""
import hashlib
import json
from pathlib import Path

import openvino as ov
import torch
from ultralytics import YOLO

from gated_p2 import GatedP2, install


class GateInputs(GatedP2):
    def forward(self, context, detail):
        return super().forward([context, detail])


def main():
    root = Path("runs/generalization")
    config = json.loads((root / "video_selected.json").read_text("utf8"))["video_selected"]
    path = root / "p2p5_epoch6.pt"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == config["source_sha256"]
    torch.manual_seed(42)
    torch.set_num_threads(2)
    net = YOLO(path).model.cpu().float().eval()
    head = net.model[-1]
    head.end2end = True
    head.max_det = config["output_shape"][1]
    assert head.end2end and net.stride.tolist() == [4, 8, 16, 32]
    before = sum(p.numel() for p in net.parameters())
    inputs = [torch.rand(1, 3, *hw) for hw in ([640, 640], config["imgsz"])]
    with torch.no_grad():
        reference = [net(x)[0] for x in inputs]
    gate = install(net)
    assert sum(p.numel() for p in net.parameters()) - before == gate.np == 129
    print("Parameters", before, "->", before + gate.np)
    with torch.no_grad():
        for x, ref in zip(inputs, reference):
            out = net(x)[0]
            assert list(out.shape) == config["output_shape"] and torch.isfinite(out).all()
            torch.testing.assert_close(out, ref, rtol=0, atol=0)
            print("PASS identical initial outputs", list(x.shape), list(out.shape))
    net.requires_grad_(False)
    gate.requires_grad_(True)
    raw = net(inputs[1])[1]["one2many"]
    raw["scores"][:, :, :100].square().mean().backward()
    grad = gate.score.weight.grad
    assert torch.isfinite(grad).all() and grad.abs().sum() > 0
    print("PASS nonzero gradient from detection head", grad.norm().item())
    with torch.no_grad():
        gate.score.weight[0, 0, 0, 0] = .5
        feature = torch.ones(1, 64, 2, 2)
        feature[:, 0, 0, 0] = -1
        a, b = gate([feature, feature]).chunk(2, dim=1)
        assert a[0, 1, 0, 0] > 1 > b[0, 1, 0, 0] and a[0, 1, 1, 1] < 1 < b[0, 1, 1, 1]
        changed = net(inputs[1])[0]
        assert torch.isfinite(changed).all() and not torch.equal(reference[1], changed)
    print("PASS spatial weighting and propagation. No training, no saved weights.")
    with torch.no_grad():
        block = GateInputs().eval()
        block.score.weight.normal_(std=.05)
        features = (torch.randn(1, 64, 136, 240), torch.randn(1, 64, 136, 240))
        expected = block(*features)
        assert not torch.equal(expected, torch.cat(features, 1))
        ir = ov.convert_model(block, example_input=features)
        compiled = ov.Core().compile_model(ir, "CPU", {"INFERENCE_PRECISION_HINT": "f32", "INFERENCE_NUM_THREADS": 2})
        actual = torch.from_numpy(compiled([x.numpy() for x in features])[0])
        torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
        print("PASS isolated gate OpenVINO CPU FP32, max absolute error", (actual - expected).abs().max().item())


if __name__ == "__main__":
    main()
