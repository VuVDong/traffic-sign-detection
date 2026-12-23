"""Create a separate, reviewed training set. Run from the project root on the training host."""
import argparse
import csv
import hashlib
import random
import shutil
from pathlib import Path

import cv2
import numpy as np
import yaml

from prepare_small_signs import BASE, overlaps, paste

WORK = Path("runs/generalization")
ASSETS = WORK / "symbols"


def read(path):
    with path.open(encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def symbols():
    icons = []
    for item in read(ASSETS / "classes.csv"):
        p = ASSETS / (item["name"] + ".png")
        assert p.resolve().parent == ASSETS.resolve() and item["license"] == "PD-VietnamGov"
        assert hashlib.sha256(p.read_bytes()).hexdigest() == item["sha256"]
        icon = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        if icon.shape[2] == 3:
            icon = cv2.cvtColor(icon, cv2.COLOR_BGR2BGRA)
        assert icon.shape[2] == 4
        icons.append((item["name"], int(item["class_id"]), icon))
    assert len(icons) == 74 and len({c for _, c, _ in icons}) == 64
    return icons


def add_icon(frame, boxes, icon, rng):
    h, w = frame.shape[:2]
    side = rng.choice([10, 13, 17, 20, 23, 26, 30, 36, 44, 56]) * w / 640
    ratio = icon.shape[1] / icon.shape[0] * rng.uniform(.72, 1.1)
    a, d = round(side * min(1., ratio)), round(side * min(1., 1/ratio))
    for _ in range(35):
        x = rng.randint(1, w - a - 1)
        y = rng.randint(int(.1*h), int(.62*h)-d)
        rect = (x, y, x+a, y+d)
        if not overlaps(rect, boxes):
            break
    else:
        return None
    tile = cv2.resize(icon, (a, d), interpolation=cv2.INTER_AREA).astype(np.float32)
    mask = tile[:, :, 3:] / 255
    dest = frame[y:y+d, x:x+a]
    strength = rng.uniform(.5, 1.15)
    color = tile[:, :, :3] * strength + rng.uniform(-8, 45)
    if rng.random() < .4:
        color = color * .7 + color.mean(axis=2, keepdims=True) * .3
    combined = mask * color + (1-mask) * dest
    dest[:] = np.clip(cv2.GaussianBlur(combined, (3, 3), rng.uniform(.25, .9)), 0, 255)
    return rect


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--review", action="store_true")
    parser.add_argument("--road", action="store_true")
    args = parser.parse_args()
    reviewed = args.review or args.road
    out = WORK / ("road_mix" if args.road else "review_mix" if reviewed else "template_mix")
    cv2.setNumThreads(1)
    rng = random.Random(65)
    icons = symbols()
    if args.road:
        path = WORK / "road_signs.npz"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == "7f80aafe8cef99e004a9dfda24a1aaad8a52c24b1d3d686ab2a74a5a536af841"
        with np.load(path, allow_pickle=False) as data:
            assert data["images"].shape == (94, 48, 48, 3)
            assert len(set(data["frames"])) == 60 and len(set(data["classes"])) == 20
            signs = [(f"road_{j}", int(c), im) for j, c, im in zip(data["ids"], data["classes"], data["images"])]
        assert len(signs) == 94 and all(0 <= c < 82 and c not in (54, 55) for _, c, _ in signs)
        rng.shuffle(signs)
    changes = ASSETS / "train_60kmh_review.csv"
    excluded = set()
    if reviewed:
        from speed_icons import speed_icons
        icons.extend(speed_icons())
        changes = WORK / "train_review_v2.csv"
        assert hashlib.sha256(changes.read_bytes()).hexdigest() == "8069eb678110969ae63c489624ba644d1b8e02fa011969f49bd69d66a5317b9d"
        # Omit whole images when a speed sign cannot be read, to avoid teaching a false background.
        excluded = {"4075", "4260"}
    fixes = {(r["stem"], int(r["row"])): r for r in read(changes) if r["stem"] not in excluded}
    assert len(fixes) == (272 if reviewed else 32)
    out.mkdir(exist_ok=False)
    for part in ("train", "val"):
        skip = shutil.ignore_patterns(*(s + ".*" for s in excluded)) if part == "train" else None
        for kind in ("images", "labels"):
            shutil.copytree(BASE / part / kind, out / part / kind, ignore=skip)
    train = out / "train"
    scenes = []
    for r in read(BASE / "split_manifest.csv"):
        if r["split"] != "train" or r["stem"] in excluded:
            continue
        stem = r["stem"]
        w, h = int(r["new_w"]), int(r["new_h"])
        label = train / "labels" / (stem + ".txt")
        lines = label.read_text(encoding="utf-8-sig").splitlines()
        boxes = []
        changed = False
        for n, line in enumerate(lines, 1):
            fix = fixes.pop((stem, n), None)
            if fix:
                assert line == fix["annotation"] and line.split()[0] == fix["class_id"]
                c = int(fix["proposed_class_id"])
                assert -1 <= c < 82
                changed = True
                if c == -1:
                    lines[n-1] = ""
                    continue
                lines[n-1] = str(c) + " " + line.split(" ", 1)[1]
            _, x, y, a, d = map(float, line.split())
            boxes.append(((x-a/2)*w, (y-d/2)*h, (x+a/2)*w, (y+d/2)*h))
        if changed:
            lines = [ln for ln in lines if ln]
            label.write_text("".join(ln + "\n" for ln in lines))
        if w >= 480 and w/h > 1.25 and all(r-l < .23*w for l, _, r, _ in boxes):
            scenes.append((stem, boxes, lines))
    assert not fixes and scenes
    positives = [s for s in icons if s[1] != 82]
    negatives = [s for s in icons if s[1] == 82]
    counts = {}
    with (out / "sources.csv").open("x", newline="") as stream:
        log = csv.writer(stream)
        log.writerow(["image", "scene", "symbol", "class_id", "x1", "y1", "x2", "y2", "condition"])
        for i in range(3300):
            name = f"synthetic_{i:04d}"
            stem, original, labels = rng.choice(scenes)
            frame = cv2.imread(str(train / "images" / (stem + ".jpg")))
            h, w = frame.shape[:2]
            boxes, lines = original.copy(), labels.copy()
            mode = rng.choice(["natural", "natural", "natural", "dark", "glare", "haze"])
            if mode == "dark":
                frame = np.uint8(frame * rng.uniform(.12, .48))
            for n in range(3):
                if args.road and n == 0 and i % 3 != 2:
                    symbol, c, icon = signs[(i - i//3) % len(signs)]
                    rect = paste(frame, icon, boxes, rng, c)
                else:
                    bank = negatives if n == 2 and rng.random() < .35 else positives
                    symbol, c, icon = rng.choice(bank)
                    rect = add_icon(frame, boxes, icon, rng)
                if rect is None:
                    continue
                x, y, r, b = rect
                assert 0 <= x < r <= w and 0 <= y < b <= h and not overlaps(rect, boxes)
                boxes.append(rect)
                log.writerow([name, stem, symbol, c, *rect, mode])
                counts[c] = counts.get(c, 0) + 1
                if c != 82:
                    lines.append(f"{c} {(x+r)/(2*w):.7f} {(y+b)/(2*h):.7f} {(r-x)/w:.7f} {(b-y)/h:.7f}")
            if mode == "glare":
                light = np.linspace(rng.uniform(70, 160), 0, h).reshape(h, 1, 1)
                frame = np.uint8(np.clip(frame*.75 + light, 0, 255))
            if mode == "haze":
                frame = cv2.convertScaleAbs(frame, alpha=.60, beta=72)
            if rng.random() < .4:
                frame = cv2.GaussianBlur(frame, (5, 5), rng.uniform(.35, 1.1))
            image = train / "images" / (name + ".jpg")
            if image.exists() or not cv2.imwrite(str(image), frame, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(65, 96)]):
                raise OSError(image)
            with (train / "labels" / (name + ".txt")).open("x") as label:
                label.write("\n".join(lines) + "\n")
    assert set(counts) == {c for _, c, _ in icons} and sum(counts.values()) > 9600
    assert len(list((train / "images").glob("*.jpg"))) == 11336 - len(excluded)
    assert len(list((out / "val/images").glob("*.jpg"))) == 994
    if reviewed:
        assert counts[57] > 100 and not (train / "labels/1009.txt").read_text().strip()
    cfg = yaml.safe_load((BASE / "data.yaml").read_text(encoding="utf-8"))
    cfg.pop("test", None)
    cfg.update(path=str(out.resolve()), train="train/images", val="val/images")
    (out / "data.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    jobs = [("p2p5", "best")] if reviewed else [("p2p5", "epoch5"), ("base", "best")]
    for key, src in jobs:
        cfg = yaml.safe_load((WORK / (key + ".yaml")).read_text())
        cfg["model_profiles"]["yolo26n"]["weights"] = str(WORK / f"train/{key}/weights/{src}.pt")
        cfg["dataset"]["data_yaml"] = str(out / "data.yaml")
        cfg["training"].update(lr0=.00010, warmup_epochs=1)
        cfg["augmentation"].update(mosaic=.20, scale=.25, close_mosaic=3)
        assert cfg["augmentation"]["fliplr"] == cfg["augmentation"]["flipud"] == 0
        prefix = "road_" if args.road else "review_" if reviewed else "symbols_"
        with (WORK / (prefix + key + ".yaml")).open("x", encoding="utf-8") as f:
            yaml.safe_dump(cfg, f)
    print("new signs", sum(counts.values()) - counts[82], "negatives", counts[82], "backgrounds", len(scenes))


if __name__ == "__main__":
    main()
