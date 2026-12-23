"""Small crop classifier. With --review, add reviewed crops from separate public sources."""
import argparse
import csv
import hashlib
import sys
from pathlib import Path
import time
import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from sign_verifier import SIDE, patch

OUT = Path("runs/generalization/verifier")
BG = 82


def samples(part, corrected=False):
    root = Path("data/processed") / part
    rng = np.random.default_rng(42)
    pixels, labels = [], []
    changes = Path("reports/scene_review") / ("train_review_v2.csv" if corrected else "train_60kmh_review.csv")
    if corrected:
        assert hashlib.sha256(changes.read_bytes()).hexdigest() == "8069eb678110969ae63c489624ba644d1b8e02fa011969f49bd69d66a5317b9d"
    with changes.open(encoding="utf-8-sig") as f:
        reviewed = {(r["stem"], int(r["row"])): r for r in csv.DictReader(f)} if part == "train" else {}
    for file in sorted((root / "labels").glob("*.txt")):
        im = cv2.imread(str(root / "images" / (file.stem + ".jpg")))
        h, w = im.shape[:2]
        boxes = []
        for i, line in enumerate(file.read_text(encoding="utf-8-sig").splitlines(), 1):
            c, x, y, a, d = map(float, line.split())
            review = reviewed.pop((file.stem, i), None)
            if review:
                assert line == review["annotation"] and c == int(review["class_id"])
                c = int(review["proposed_class_id"])
            box = ((x-a/2)*w, (y-d/2)*h, (x+a/2)*w, (y+d/2)*h)
            boxes.append(box)
            if c != -1 and min(a*w, d*h) >= 8:
                labels.append(int(c))
                pixels.append(patch(im, box))
        for _ in range(5):
            side = rng.integers(10, min(h, w, 100))
            x, y = rng.integers(0, [w-side, h-side])
            if all(x+side < a or x > u or y+side < b or y > v for a, b, u, v in boxes):
                pixels.append(patch(im, (x, y, x+side, y+side)))
                labels.append(BG)
                break
    assert not reviewed and set(labels) == set(range(BG+1)) - ({57} if corrected and part == "train" else set())
    return torch.from_numpy(np.stack(pixels)), torch.tensor(labels)


def network():
    layers = []
    ch = 3
    for nc in (24, 48, 80):
        layers.extend((nn.Conv2d(ch, nc, 3, padding=1, stride=2, bias=False), nn.BatchNorm2d(nc), nn.ReLU(),
                       nn.Conv2d(nc, nc, 3, padding=1, bias=False), nn.BatchNorm2d(nc), nn.ReLU()))
        ch = nc
    return nn.Sequential(*layers, nn.Flatten(), nn.Dropout(.3), nn.Linear(ch*5*5, BG+1))


def transform(x, train=False, contrast=False):
    x = x.permute(0, 3, 1, 2).float() / 255.
    if train:
        n = len(x)
        angle = torch.randn(n) * .09
        affine = torch.stack((1+torch.randn(n)*.09, -angle, torch.randn(n)*.09,
                              angle, 1+torch.randn(n)*.09, torch.randn(n)*.09), dim=1)
        grid = F.affine_grid(affine.view(-1, 2, 3), x.size(), align_corners=False)
        x = F.grid_sample(x, grid, padding_mode="border", align_corners=False)
        x = x ** (.6+torch.rand(n, 1, 1, 1)*1.1)
        if contrast:
            # Vary contrast and colour cast independently of sign type.
            gain = torch.rand(n, 1, 1, 1) * .95 + .35
            mean = x.mean((2, 3), keepdim=True)
            x = mean + gain * (x - mean)
            x = x * (.7 + torch.rand(n, 3, 1, 1)*.6) + torch.rand(n, 1, 1, 1)**4 * .35
            if torch.rand(()) < .25:
                x = F.avg_pool2d(x, (1, 3), stride=1, padding=(0, 1), count_include_pad=False)
        x = x * (.45+torch.rand(n, 1, 1, 1)*.95) + torch.randn(n, 3, 1, 1)*.06
        x = (x + torch.randn_like(x)*.025).clamp(0, 1)
        if torch.rand(()) < .55:
            x = F.interpolate(F.interpolate(x, size=int(torch.randint(10, 29, ())), mode="bilinear",
                                            align_corners=False), size=SIDE, mode="bilinear", align_corners=False)
    dims = (1, 2, 3)
    return (x - x.mean(dims, keepdim=True)) / (x.std(dims, keepdim=True) + .05)


def extra_crops(x, y):
    evaluation = set()
    for folder in ("roadbuddy_eval", "roadbuddy_test_eval"):
        with (Path("data") / folder / "reviewed_frames.csv").open(encoding="utf-8-sig") as f:
            evaluation.update(r["source"] for r in csv.DictReader(f))
    crops, labels = [], []
    manifest = Path("reports/scene_review/extra_crops.csv")
    assert hashlib.sha256(manifest.read_bytes()).hexdigest() == "97a3523cb6130e71751b944983dc6b094ecc66e3f20ef5e58c2f6e87fd8ab0a0"
    root = Path("data/generalization/roadbuddy/frames")
    with manifest.open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            path = root / row["file"]
            assert path.parent.resolve() == root.resolve() and path.name.split("_")[1] not in evaluation
            assert hashlib.sha256(path.read_bytes()).hexdigest() == row["sha256"]
            im = cv2.imread(str(path))
            box = tuple(int(row[k]) for k in ("x", "y", "r", "b"))
            assert 0 <= box[0] < box[2] <= im.shape[1] and 0 <= box[1] < box[3] <= im.shape[0]
            crops.append(patch(im, box))
            labels.append(int(row["review"]))
    assert len(labels) == 159 and 57 in labels and labels.count(BG) == 28
    return torch.cat([x, torch.from_numpy(np.stack(crops)).repeat(8, 1, 1, 1)]), torch.cat([y, torch.tensor(labels * 8)])


def augment_templates(x, y, corrected=False):
    rng = np.random.default_rng(42)
    root = Path("data/generalization/sign_templates")
    bg = x[y == BG].numpy()
    pixels, labels = [], []
    icons = []
    with (root / "classes.csv").open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            c = int(row["class_id"])
            png = root / (row["name"] + ".png")
            if not 0 <= c <= BG or png.parent.resolve() != root.resolve():
                raise ValueError(row)
            if hashlib.sha256(png.read_bytes()).hexdigest() != row["sha256"]:
                raise ValueError(png)
            icon = cv2.imread(str(png), cv2.IMREAD_UNCHANGED)
            if icon.ndim == 3 and icon.shape[2] == 3:
                icon = cv2.cvtColor(icon, cv2.COLOR_BGR2BGRA)
            assert icon.shape[2] == 4
            icons.append((row["name"], c, icon))
    if corrected:
        from speed_icons import speed_icons
        icons.extend(speed_icons())
    for _, c, icon in icons:
        for _ in range(120 if c != BG else 40):
            h, w = rng.integers(28, 37, size=2)
            src = cv2.resize(icon, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32)
            back = bg[rng.integers(len(bg))].copy()
            i, j = (SIDE-h)//2, (SIDE-w)//2
            dst = back[i:i+h, j:j+w]
            alpha = src[:, :, 3:] / 255.
            strength = rng.uniform(.3, 1.2)
            tint = rng.uniform(-15, 60, (1, 1, 3))
            dst[:] = np.clip((1-alpha)*dst + alpha*(src[:, :, :3]*strength+tint), 0, 255)
            pixels.append(cv2.GaussianBlur(back, (5, 5), rng.uniform(.45, 1.6)))
            labels.append(c)
    assert len(set(labels)) >= 20 and BG in labels
    return torch.cat([x, torch.from_numpy(np.stack(pixels))]), torch.cat([y, torch.tensor(labels)])


def export(out):
    import openvino as ov

    class Classifier(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = network()
            self.net.load_state_dict(torch.load(out / "best.pt", map_location="cpu", weights_only=True))

        def forward(self, crops):
            return self.net(transform(crops)).softmax(1)

    model = Classifier().eval()
    sample = torch.randint(256, (5, SIDE, SIDE, 3), dtype=torch.uint8)
    ir = ov.convert_model(model, example_input=sample, input=[-1, SIDE, SIDE, 3])
    target = out / "classifier.xml"
    if target.exists() or target.with_suffix(".bin").exists():
        raise FileExistsError(target)
    ov.save_model(ir, target)
    compiled = ov.Core().compile_model(str(target), "CPU", {"INFERENCE_NUM_THREADS": 1})
    for n in (1, 5):
        probs = compiled([sample[:n].numpy()])[0]
        assert probs.shape == (n, 83)
        np.testing.assert_allclose(probs, model(sample[:n]).detach().numpy(), atol=.005)
    print("Verified", target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--templates", action="store_true")
    parser.add_argument("--review", action="store_true", help="Use reviewed train labels, speed symbols and extra crops")
    parser.add_argument("--contrast", action="store_true", help="Fine-tune the reviewed verifier on low-contrast crops")
    parser.add_argument("--export", action="store_true")
    args = parser.parse_args()
    out = OUT.with_name("verifier_templates") if args.templates else OUT
    if args.review:
        out = OUT.with_name("verifier_review")
    if args.contrast:
        args.review = True
        out = OUT.with_name("verifier_contrast")
    torch.manual_seed(42)
    torch.set_num_threads(5)
    cv2.setNumThreads(1)
    if args.export:
        return export(out)
    out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    x, y = samples("train", args.review)
    vx, vy = samples("val")
    if args.templates or args.review:
        x, y = augment_templates(x, y, args.review)
    if args.review:
        x, y = extra_crops(x, y)
    assert set(y.tolist()) == set(range(BG+1))
    print("train/val", len(y), len(vy), flush=True)
    net = network().to(memory_format=torch.channels_last)
    if args.contrast:
        net.load_state_dict(torch.load(OUT.with_name("verifier_review") / "best.pt", map_location="cpu",
                                       weights_only=True))
        check = transform(x[:32], True, True)
        assert check.shape == (32, 3, SIDE, SIDE) and torch.isfinite(check).all()
    opt = torch.optim.AdamW(net.parameters(), lr=.00035 if args.contrast else .002)
    epochs = 15 if args.contrast else 30
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    weights = y.bincount().float().rsqrt()[y]
    best = 0
    for epoch in range(epochs):
        net.train()
        idx = torch.multinomial(weights, 19200, replacement=True)
        for i in idx.split(128):
            opt.zero_grad(set_to_none=True)
            logits = net(transform(x[i], True, args.contrast).contiguous(memory_format=torch.channels_last))
            loss = F.cross_entropy(logits, y[i], label_smoothing=.02)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite loss")
            loss.backward()
            opt.step()
        scheduler.step()
        net.eval()
        with torch.no_grad():
            pred = torch.cat([net(transform(batch)) for batch in vx.split(128)]).argmax(1)
            acc = (pred == vy).float().mean().item()
            macro = (vy[pred == vy].bincount(minlength=BG+1) / vy.bincount()).mean().item()
        if macro > best:
            torch.save(net.state_dict(), out / "candidate.pt")
            (out / "candidate.pt").replace(out / "best.pt")
            best = macro
        print(epoch+1, round(acc, 4), round(macro, 4), int(time.monotonic()-start), flush=True)


if __name__ == "__main__":
    main()
