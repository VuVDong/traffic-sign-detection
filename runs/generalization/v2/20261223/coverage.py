"""Audit the coverage of previously reviewed frames, without decoding any held-out trip."""
import csv
from collections import Counter
from pathlib import Path

OUT = Path("reports/v2_20261223/coverage_checked")


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main():
    days = {(r["sample"], r["video"]): r["overlay_day"]
            for r in read(Path("reports/scene_review/roadbuddy_camera_days.csv"))}
    routes, table = {}, []
    for sample, folder in (("course", "course_eval"), ("night", "dashcam_eval"),
                           ("A", "roadbuddy_eval"), ("B", "roadbuddy_test_eval"),
                           ("PHENIKAA", "generalization/phenikaa")):
        root = Path("data") / folder
        road = sample in ("A", "B")
        frames = read(root / ("reviewed_frames.csv" if road else "frames.csv"))
        labels = read(root / "review.csv")
        assert {r["image"] for r in labels} <= {r["image"] for r in frames}
        assert all(-2 <= int(r["class_id"]) < 82 and int(r["class_id"]) not in (54, 55) for r in labels)
        if road:
            routes[sample] = frames
            for r in frames:
                r["overlay"] = days[sample, r["video"]]
        key = "group" if road else "view"
        groups = {r.get(key, "all") for r in frames}
        for group in sorted(groups | {"all", "small"}):
            rows = [r for r in frames if group in ("all", "small") or r[key] == group]
            names = {r["image"] for r in rows}
            assert len(names) == len(rows)
            refs = [r for r in labels if r["image"] in names]
            known = [r for r in refs if int(r["class_id"]) >= 0]
            if group == "small":
                width = 1920 if sample == "PHENIKAA" else 1280
                known = [r for r in known if (int(r["x2"])-int(r["x1"])) * (int(r["y2"])-int(r["y1"]))
                         < (64 * width / 1280)**2]
            table.append(dict(sample=sample, group=group, verified_new_trips=0,
                              clips=len({r["video"] for r in rows}) if "video" in rows[0] else "",
                              camera_day_groups=len({r["overlay"] for r in rows}) if road else "",
                              frames=len(names), frames_with_boxes=len({r["image"] for r in refs}),
                              frames_no_boxes=len(names - {r["image"] for r in refs}),
                              confirmed_negatives="unknown", classes=len({r["class_id"] for r in known}),
                              gt=len(known), tracks=len({(r["image"].split("_")[0], r["track"]) for r in known}),
                              uncertain=sum(r["class_id"] == "-1" for r in refs),
                              outside=sum(r["class_id"] == "-2" for r in refs)))
    assert [(r["frames"], r["gt"]) for r in table if r["group"] == "all"] == [
        (156, 204), (168, 103), (203, 289), (175, 262), (51, 57)]
    assert [(r["gt"], r["tracks"]) for r in table if r["group"] == "small"] == [
        (156, 24), (92, 14), (277, 72), (243, 70), (52, 6)]
    a, b = routes["A"], routes["B"]
    assert len({r["image_sha256"] for r in a+b}) == len(a+b) == 378
    distance = min((int(x["phash"], 16) ^ int(y["phash"], 16)).bit_count() for x in a for y in b)
    counts = {k: Counter((r["overlay"], r["video"]) for r in v) for k, v in routes.items()}
    assert all(n == 7 for c in counts.values() for n in c.values())
    OUT.mkdir(exist_ok=False)
    for key, rows in (("coverage", table), ("camera_days", [
            dict(overlay_day=d, **{k: sum(day == d for day, _ in c) for k, c in counts.items()})
            for d in sorted(set(days.values()))])):
        with (OUT / (key + ".csv")).open("x", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    print("A/B minimum pHash distance", distance)
    print("B clips sharing an A camera-day group", sum(day in {r["overlay"] for r in a} for day, _ in counts["B"]))


if __name__ == "__main__":
    main()
