"""Score cached proposals only. Run from the project root after verify_crops.py."""
from collections import Counter, deque
import contextlib
import csv
import hashlib
import io
import json
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path[:0] = ["src", "runs/generalization"]
from evaluate_dashcam import COURSE_DATA, DATA, ROAD_DATA, ROAD_TEST, LIGHTS, load_sample, score
from error_analysis import box_iou_matrix
from rain_trial import select
from roadbuddy_video import CONF, MODEL, verify
from sequence import FLOOR

HERE = Path(__file__).resolve().parent
RUN = MODEL.parent
OLD = RUN / "sequence_trial"
RAIN = OLD / "rain"
PH = Path("data/generalization/phenikaa")
BENCH = Path("reports/benchmark")
REPORT = Path("reports/v2_20261223/vision")
KEYS = "frames tracks hit_tracks gt tp fp fn uncertain outside ignored_predictions".split()


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def save(path, rows):
    with path.open("x", encoding="utf8", newline="") as dest:
        writer = csv.DictWriter(dest, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def apply_verdict(pred, veto, pair, name, box, alt, prob):
    pred[name].append(box)
    if prob < .80 or alt == box[4]:
        veto[name].append(box)
    if {int(box[4]), int(alt)} == {23, 24} and prob >= .80:
        box = [*box[:4], int(alt), box[5]]
    pair[name].append(box)


def dev(rows, source, checks):
    methods = {m: {f["image"]: [] for f in rows} for m in ("floor", "sequence", "veto", "pair")}
    for row in rows:
        name, i = row["image"], int(row["frame_index_0"])
        a = source[row["video"]]
        # Sequence keeps a box supported by one strong detection or by a three-frame streak.
        history = a[(a[:, 0] >= i-3) & (a[:, 0] < i)]
        indices = np.flatnonzero((a[:, 0] == i) & ~np.isin(a[:, 5], list(LIGHTS)))
        probs = checks.get(name, np.empty((0, 4)))
        assert np.array_equal(indices, probs[:, 0])
        for j, (_, p, alt, q) in zip(indices, probs):
            box = a[j, 1:].tolist()
            assert box[5] >= FLOOR
            methods["floor"][name].append(box)
            same = history[history[:, 5] == box[4]]
            prev = same[box_iou_matrix(a[j:j+1, 1:5], same[:, 1:5])[0] >= .30]
            strong = (prev[:, 6] >= CONF).any()
            prior = prev[prev[:, 0] == i-1, 1:5]
            earlier = same[same[:, 0] == i-2, 1:5]
            streak = p >= .80 and (box_iou_matrix(prior, earlier) >= .30).any()
            if box[5] >= CONF or strong or streak:
                apply_verdict(methods["sequence"], methods["veto"], methods["pair"], name, box, alt, q)
    return methods


def public(sample, path):
    boxes = json.loads(path.read_text())
    flags = [r for r in read(OLD / "contrast_vetoes.csv") if r["sample"] == sample]
    pred, veto, pair = ({name: [] for name in boxes} for _ in range(3))
    for name, rows in boxes.items():
        for box in rows:
            if box[4] in LIGHTS:
                continue
            alt, p = box[4], 0
            for v in flags:
                if name == v["image"] and box[4] == int(v["cls"]) and np.allclose(
                        box[:4], [float(v[k]) for k in ("x1","y1","x2","y2")], rtol=0, atol=.001):
                    assert abs(box[5] - float(v["conf"])) < 1e-5
                    alt, p = int(v["alternative"]), float(v["probability"])
                    flags.remove(v)
                    break
            apply_verdict(pred, veto, pair, name, box, alt, p)
    assert not flags, (sample, len(flags))
    return dict(sequence=pred, veto=veto, pair=pair)


def rain_filters():
    with np.load(RAIN / "clahe_candidates.npz") as f:
        boxes, meta = f["boxes"], f["meta"]
    assert len(boxes) == 13056 and len(meta) == 400
    results = {"clahe": {}, "clahe5": {}}
    for method, depth in [("clahe", 0), ("clahe5", 5)]:
        for i, (view, idx, image) in enumerate(meta):
            if int(idx) == 0:
                past = deque(maxlen=depth)
            assert int(idx) == i % 200 and view == ("rain" if i < 200 else "cross")
            a = boxes[boxes[:, 0] == i]
            ids, top = a[:, 5].astype(int), a[:, 7].astype(int)
            # select needs only the winning verifier score and the detector class score.
            p = np.zeros((len(a), 83), np.float32)
            p[np.arange(len(a)), ids] = a[:, 9]
            p[np.arange(len(a)), top] = a[:, 8]
            assert np.array_equal(p.argmax(1), top)
            b, s, c = select(a[:, 1:5].astype("f"), a[:, 6].astype("f"), ids, p, past)
            if image:
                results[method][image] = np.column_stack((b, c, s)).tolist()
    for method, ref in [("clahe", json.loads((RAIN / "contrast_outputs.json").read_text())["rgb"]),
                        ("clahe5", json.loads((RAIN / "replay_predictions.json").read_text()))]:
        assert results[method].keys() == ref.keys()
        for key, boxes in ref.items():
            signs = [b for b in boxes if b[4] not in LIGHTS]
            assert np.allclose(results[method][key], signs, rtol=0, atol=.001), (method, key)
    return results


def missed(labels, base, candidates, seq):
    # Exclusive buckets at PA1. A/B only expose weak candidates already accepted by Sequence.
    counts = Counter()
    for name, refs in labels.items():
        gt = np.asarray([b for _, b in refs if b[4] >= 0]).reshape(-1,5)
        used = set()
        for det in sorted(base[name], key=lambda b: -b[5]):
            overlap = box_iou_matrix(np.array([det[:4]]),gt[:, :4])[0]
            match = max(((iou,j) for j,iou in enumerate(overlap) if j not in used and iou >= .5
                         and gt[j,4] == det[4]), default=None)
            if match:
                used.add(match[1])
        for j, truth in enumerate(gt):
            if j in used:
                continue
            det = np.asarray(candidates[name]).reshape(-1, 6)
            overlaps = box_iou_matrix(truth[None,:4], det[:,:4])[0]
            good = det[(overlaps >= .5) & (det[:,4] == truth[4])]
            if (good[:,5] >= CONF).any():
                reason = "competition"
            elif len(good):
                reason = "low_accepted" if any(d.tolist() in seq[name] for d in good) else "low_rejected"
            elif (overlaps >= .5).any():
                reason = "wrong_class"
            elif (overlaps >= .1).any():
                reason = "partial"
            else:
                reason = "none_visible"
            counts[reason] += 1
    return {k:counts[k] for k in "competition low_accepted low_rejected wrong_class partial none_visible".split()}


def metrics(sample, labels, methods, rows):
    results = []
    for name, predictions in methods.items():
        assert predictions.keys() == labels.keys()
        for group in ["all", "small"] + sorted({r["group"] for r in rows if "group" in r}):
            names = [r["image"] for r in rows if group in ("all", "small") or r["group"] == group]
            assert names and len(set(names)) == len(names)
            with contextlib.redirect_stdout(io.StringIO()):
                z = score(names, labels, predictions, False, conf=0, small=group=="small")
            classes = {b[4] for img in names for _, b in labels[img] if b[4] >= 0 and
                       (group != "small" or (b[2]-b[0])*(b[3]-b[1]) < 4096)}
            assert z["tp"] + z["fn"] == z["gt"] and z["hit_tracks"] <= z["tracks"]
            results.append(dict(sample=sample, method=name, group=group,
                          clips=len({r.get("video", r.get("view")) for r in rows if r["image"] in names}),
                          classes=len(classes), no_reference=sum(not labels[img] for img in names),
                          **{k:z[k] for k in KEYS + ["precision", "recall", "f1"]}))
    return results


def check(rows, sample):
    records = {(r["method"],r["group"]):r for r in rows}
    if sample in ("course","night"):
        folder = "course_eval" if sample == "course" else "dashcam_eval"
        refs = [("pa1", r) for r in read(BENCH/"video_selected_dev.csv") if r["sample"]==folder]
        refs += [(r["rule"],r) for r in read(OLD/"contrast_dev.csv")
                 if r["group"]==folder and r["rule"] in ("sequence","veto")]
    elif sample in ("a", "b"):
        refs = [("pa1",r) for r in read(BENCH/f"roadbuddy_{sample}_video_accuracy.csv")]
        refs += [("sequence",r) for r in read(OLD/f"{sample}.csv")]
        refs += [("veto",r) for r in read(OLD/"contrast_external.csv")
                 if r["sample"]==sample and r["rule"]=="veto"]
    else:
        refs = [(r["mode"].replace("video_selected","pa1"),r) for r in read(RAIN/"scores.csv")
                if r["view"]==sample and r["mode"]!="yolo26n"]
        refs += [("clahe5",r) for r in read(RAIN/"replay.csv") if r["view"]==sample]
    if sample not in ("rain", "cross"):
        refs += [("clahe5",r) for r in read(RAIN/f"regression_{sample}.csv")]
    n = 0
    for method, ref in refs:
        group = "small" if ref.get("small")=="True" else ref.get("group","all")
        if group == "day_all":
            continue
        if group in ("street_all","course_eval","dashcam_eval"):
            group = "all"
        row = records[method,group]
        for k in KEYS:
            if k in ref:
                assert row[k]==int(ref[k]), (sample,method,group,k,row[k],ref[k])
        n += 1
    print(sample,"checked",n,flush=True)
    return n

def main():
    cv2.setNumThreads(1)
    verify(MODEL, "513094e16ce97c6343603688e86d0a36bd8c760ef69c1f9e0e9374a33a3195df")
    records, errors, all_preds = [], [], {}
    validations = 0
    with np.load(RUN / "dev_sequence_scores.npz") as archive, np.load(HERE / "verification.npz") as checks:
        source, probs = dict(archive), dict(checks)
    for sample, folder in [("course",COURSE_DATA),("night",DATA),("a",ROAD_DATA),("b",ROAD_TEST)]:
        if sample == "b" and not (HERE.parent / "b_predictions.json").exists():
            print("B pending", flush=True)
            continue
        rows, labels = load_sample(folder)
        if sample in ("course", "night"):
            methods = dev(rows,source,probs)
        else:
            methods = public(sample, (OLD if sample=="a" else HERE.parent) / f"{sample}_predictions.json")
        seq = methods["sequence"]
        base = {n:[b for b in det if b[5] >= CONF] for n,det in seq.items()}
        methods = {"pa1":base, **methods, "clahe5":json.loads((RAIN/f"regression_{sample}.json").read_text())}
        z = metrics(sample,labels,methods,rows)
        validations += check(z,sample)
        err = missed(labels,base,methods.get("floor",seq),seq)
        assert sum(err.values())==z[0]["fn"], (err,z[0])
        if "floor" not in methods:
            err["low_rejected"] = None
        errors.append(dict(sample=sample,cache="floor" if "floor" in methods else "sequence",**err))
        records.extend(z)
        all_preds[sample] = methods

    verify(PH/"ledger.csv","6eef35fdf3386d48d9e9f65fbe565a43f28548ad4fa03d526c64f217270e66fb")
    verify(PH/"review.csv","b9d0d25bb051f5865635ded4bd986b9519b257d638b99d0b98347e453023af2e")
    rain = rain_filters()
    for view in ("rain","cross"):
        rows = [r for r in read(PH/"ledger.csv") if r["image"] and r["view"]==view]
        labels = {r["image"]:[] for r in rows}
        for r in read(PH/"review.csv"):
            if r["image"] in labels:
                box = [int(r[k])*(1280/1920) for k in ("x1","y1","x2","y2")]
                labels[r["image"]].append((r["track"],[*box,int(r["class_id"])]))
        methods = {m:{n:[] for n in labels} for m in ("pa1","sequence","veto")}
        for r in read(RAIN/"predictions.csv"):
            if r["mode"] != "yolo26n" and r["image"] in labels:
                det = [float(r[k]) for k in ("x1","y1","x2","y2","class_id","score")]
                methods[r["mode"].replace("video_selected","pa1")][r["image"]].append(det)
        methods.update({m:{n:pred[n] for n in labels} for m,pred in rain.items()})
        z = metrics(view, labels, methods, rows)
        validations += check(z,view)
        records.extend(z)
        all_preds[view] = methods

    for r in records:
        if r["group"]=="all":
            print(*(r[k] for k in ("sample","method","frames","hit_tracks","tracks","tp","fp","fn")))
    print("PASS", validations, "source rows checked", errors)
    if "b" in all_preds and sys.argv[1:] == ["--save"]:
        dest = HERE / "predictions.json"
        with dest.open("x",encoding="utf8") as f:
            json.dump(all_preds,f,separators=(",",":"))
        save(REPORT / "counts.csv",records)
        save(REPORT / "misses.csv",errors)
        paths = [REPORT/"hypothesis.md", HERE/"verify_crops.py", Path(__file__).resolve(), HERE/"verification.npz",
                 RUN/"dev_sequence_scores.npz", OLD/"a_predictions.json", HERE.parent/"b_predictions.json",
                 OLD/"contrast_vetoes.csv", RAIN/"clahe_candidates.npz", RAIN/"predictions.csv",
                 *(RAIN/f"regression_{s}.json" for s in ("course","night","a","b")),
                 *(p/"review.csv" for p in (COURSE_DATA,DATA,ROAD_DATA,ROAD_TEST,PH)),
                 dest, REPORT/"counts.csv", REPORT/"misses.csv"]
        save(REPORT/"sha256.csv",[dict(path=p.resolve().relative_to(Path.cwd()).as_posix(),
                    sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in paths])


if __name__=="__main__":
    main()
