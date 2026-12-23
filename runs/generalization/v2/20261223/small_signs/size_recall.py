"""Recount PA1 development recall by apparent object size at the network input."""
import csv
import json
import sys
from bisect import bisect_right
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, "src")
from error_analysis import box_iou_matrix
from evaluate_dashcam import COURSE_DATA, DATA, LIGHTS, load_sample


def main():
    root = Path(__file__).resolve().parents[1]
    saved = json.loads((root / "vision/predictions.json").read_text(encoding="utf8"))
    manifest = json.loads((root.parents[1] / "video_selected.json").read_text(encoding="utf8"))
    height, width = manifest["video_selected"]["imgsz"]
    scale = min(height / 720, width / 1280)
    assert scale == .75
    print("sample,side_px,gt,correct,recall,missed,no_overlap_at_floor")
    for sample, folder, expected in (("course", COURSE_DATA, (204, 125)), ("night", DATA, (103, 52))):
        _, labels = load_sample(folder)
        counts = [Counter() for _ in range(4)]
        for name, entries in labels.items():
            refs = np.array([box for _, box in entries if box[4] >= 0]).reshape(-1, 5)
            if not len(refs):
                continue
            pred = np.array(sorted((p for p in saved[sample]["pa1"][name] if p[4] not in LIGHTS),
                                   key=lambda p: -p[5])).reshape(-1, 6)
            floor = np.array(saved[sample]["floor"][name]).reshape(-1, 6)
            overlaps = box_iou_matrix(floor[:, :4], refs[:, :4])
            used = set()
            for box, ious in zip(pred, box_iou_matrix(pred[:, :4], refs[:, :4])):
                match = max(((iou, j) for j, iou in enumerate(ious) if j not in used
                             and iou >= .50 and refs[j, 4] == box[4]), default=None)
                if match:
                    used.add(match[1])
            for j, (x, y, u, v, _) in enumerate(refs):
                side = ((u-x)*(v-y))**.5 * scale
                c = counts[bisect_right([8, 16, 32], side)]
                c["gt"] += 1
                c["correct"] += int(j in used)
                c["no_overlap"] += int(not (overlaps[:, j] >= .50).any())
        total = sum(counts, Counter())
        assert (total["gt"], total["correct"]) == expected
        for size, c in zip(("<8", "8-<16", "16-<32", ">=32"), counts):
            n, hit = c["gt"], c["correct"]
            print(sample, size, n, hit, round(hit/n, 5) if n else "", n-hit, c["no_overlap"], sep=",")


if __name__ == "__main__":
    main()
