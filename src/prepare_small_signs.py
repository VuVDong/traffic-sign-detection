"""Build an isolated fine-tuning set from processed train only, retaining the clean validation set."""
import csv
import random
import shutil
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml

BASE = Path("data/processed")
OUT = Path("runs/generalization/scale_mix")
TRIANGLES = {7, 9, 10, 22, 27, 28, 29, 30, 32, 34, 35, 36, 38, 42, 46, 47, 50, 72, 73, 75, 76, 77, 81}
RECTANGLES = {5, 8, 11, 14, 33, 51, 65, 68, 69, 70, 79, 80}


def overlaps(rect, boxes):
    x, y, u, v = rect
    return any(x < r and u > l and y < b and v > t for l, t, r, b in boxes)


def paste(frame, patch, boxes, rng, cls):
    """Scale a sign with a narrow context margin and return the inner sign rectangle."""
    h, w = frame.shape[:2]
    side = rng.choice((12, 16, 20, 24, 32, 40, 48)) * w / 640
    # The original square export stretched many circular signs to twice their width in height.
    ratio = patch.shape[0] / patch.shape[1] if cls in RECTANGLES else rng.uniform(.94, 1.08)
    if cls in TRIANGLES:
        ratio = rng.uniform(.85, .97)
    ph, pw = round(side * min(1, ratio)), round(side * min(1, 1/ratio))
    for _ in range(25):
        x = rng.randrange(w - pw + 1)
        y = rng.randrange(int(.15 * h), min(int(.59 * h), h - ph + 1))
        if not overlaps((x, y, x + pw, y + ph), boxes):
            break
    else:
        return None
    sign = cv2.resize(patch, (pw, ph), interpolation=cv2.INTER_AREA).astype(np.float32)
    roi = frame[y:y+ph, x:x+pw]
    # Avoid a sharp rectangular seam around the contextual border.
    dy, dx = np.ogrid[:ph, :pw]
    edge = np.minimum(np.minimum(dx, pw - 1 - dx), np.minimum(dy, ph - 1 - dy))
    alpha = np.clip((edge + .5) / max(1, .10 * min(pw, ph)), 0, 1)
    if cls not in RECTANGLES:
        dx, dy = (dx + .5) / pw, (dy + .5) / ph
        if cls in TRIANGLES:
            margin = dy * .5 + .035 - np.abs(dx - .5)
        else:
            margin = .50 - np.hypot(dx - .5, dy - .5)
        alpha *= np.clip(margin * 11, 0, 1)
    alpha = alpha[..., None]
    exposure = np.clip((roi.mean() + 40) / (sign.mean() + 40), .6, 1.25)
    roi[:] = np.clip(roi * (1 - alpha) + sign * exposure * rng.uniform(.75, 1.1) * alpha, 0, 255)
    return x + pw/12, y + ph/12, x + pw*11/12, y + ph*11/12


def main():
    rng = random.Random(42)
    cv2.setNumThreads(1)
    cfg = yaml.safe_load((BASE / "data.yaml").read_text(encoding="utf-8"))
    if cfg["nc"] != 82 or len(cfg["names"]) != 82:
        raise ValueError("Unexpected taxonomy")
    OUT.mkdir(parents=True, exist_ok=False)
    for part in ("train", "val"):
        for kind in ("images", "labels"):
            shutil.copytree(BASE / part / kind, OUT / part / kind)
    train = OUT / "train"
    donors = defaultdict(list)
    scenes = []
    with (BASE / "split_manifest.csv").open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if row["split"] != "train":
                continue
            name = row["stem"]
            w, h = int(row["new_w"]), int(row["new_h"])
            lines = (train / "labels" / (name + ".txt")).read_text().splitlines()
            boxes, classes = [], []
            for line in lines:
                c, x, y, a, b = map(float, line.split())
                boxes.append(((x-a/2)*w, (y-b/2)*h, (x+a/2)*w, (y+b/2)*h))
                classes.append(int(c))
            if w >= 480 and 1.4 <= w/h <= 2.1 and all(r-l < .23*w for l, _, r, _ in boxes):
                scenes.append((name, boxes, lines))
            for i, (x, y, r, b) in enumerate(boxes):
                a, d = r-x, b-y
                if classes[i] in (54, 55) or min(a, d) < 26 or not .42 < a/d < 2.2:
                    continue
                rect = tuple(round(z) for z in (x-a*.1, y-d*.1, r+a*.1, b+d*.1))
                if not overlaps((x+1, y+1, r-1, b-1), boxes[:i] + boxes[i+1:]):
                    donors[classes[i]].append((name, rect))
    print("backgrounds", len(scenes), "eligible classes", len(donors), flush=True)
    if not scenes or not donors:
        raise ValueError("No eligible scenes or donors")
    classes = sorted(donors)
    with (OUT / "sources.csv").open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "scene", "donor", "class_id", "left", "top", "right", "bottom"])
        for i in range(3000):
            stem = f"transfer_{i:04d}"
            name, base_boxes, original = rng.choice(scenes)
            frame = cv2.imread(str(train / "images" / (name + ".jpg")))
            h, w = frame.shape[:2]
            boxes, lines = base_boxes.copy(), original.copy()
            for _ in range(3):
                c = rng.choice(classes)
                src, (l, t, r, b) = rng.choice(donors[c])
                image = cv2.imread(str(train / "images" / (src + ".jpg")))
                sh, sw = image.shape[:2]
                patch = cv2.copyMakeBorder(image[max(0,t):b, max(0,l):r], max(0,-t), max(0,b-sh),
                                           max(0,-l), max(0,r-sw), cv2.BORDER_REPLICATE)
                dest = paste(frame, patch, boxes, rng, c)
                if dest is None:
                    continue
                boxes.append(dest)
                x, y, u, v = dest
                lines.append(f"{c} {(x+u)/(2*w):.7f} {(y+v)/(2*h):.7f} {(u-x)/w:.7f} {(v-y)/h:.7f}")
                writer.writerow([stem, name, src, c, l, t, r, b])
            if rng.random() < .35:
                frame = (frame * rng.uniform(.25, .68)).astype(np.uint8)
            path = train / "images" / (stem + ".jpg")
            if path.exists() or not cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(70, 95)]):
                raise OSError(path)
            with (train / "labels" / (stem + ".txt")).open("x") as labels:
                labels.write("\n".join(lines) + "\n")
    cfg.pop("test", None)
    cfg.update(path=str(OUT.resolve()), train="train/images", val="val/images")
    (OUT / "data.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")


if __name__ == "__main__":
    main()
