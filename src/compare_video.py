"""Screen CPU detectors on the reviewed development clips, never on a held-out trip."""
import argparse
import csv
from pathlib import Path

from evaluate_dashcam import COURSE_DATA, DATA, load_sample, predict, score
from benchmark_dashcam import measure
from inference_pipeline import ROOT_DIR, SHORT_QUEUE_REQUESTS, load_export_manifest


def compare(folder, model, tiled, manifest=None, threshold=None):
    frames, labels = load_sample(folder)
    predictions = predict(frames, "openvino_int8", folder, model=model, tiled=tiled, manifest=manifest)
    for conf in ((threshold,) if threshold is not None else (0.10, 0.15, 0.20, 0.25, 0.40, 0.55, 0.70)):
        stats = score(list(labels), labels, predictions, False, conf=conf)
        yield dict(sample=folder.name, model=model, tiled=tiled, conf=conf,
                   track_recall=stats["hit_tracks"] / stats["tracks"], **stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, help="Isolated export of fine-tuned models")
    parser.add_argument("--conf", type=float, help="Evaluate one deployment threshold on full frames")
    parser.add_argument("--speed", action="store_true", help="Measure full videos instead of scoring sampled frames")
    args = parser.parse_args()
    if args.conf is not None and not .001 <= args.conf <= 1:
        parser.error("conf must be in [0.001, 1]")
    manifest = load_export_manifest(args.manifest) if args.manifest else None
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("x", encoding="utf-8", newline="") as f:
        writer = None
        for tiled in ((False,) if args.conf is not None else (False, True)):
            for model in manifest or ("yolo26n", "yolo26n_pa1v2_p2p5"):
                for folder in (COURSE_DATA, DATA):
                    if args.speed:
                        demo = ROOT_DIR / "reports/demo"
                        clip = (demo / "course/course_046-056s.mp4" if folder == COURSE_DATA else
                                demo / "dashcam/MOVI0024_031-045s.mp4")
                        conf = args.conf or 0.25
                        rows = [dict(tiled=tiled, conf=conf,
                                     **measure(clip, SHORT_QUEUE_REQUESTS.get(model, 4), 1, 0,
                                               model=model, tiled=tiled, manifest=manifest, conf=conf))]
                    else:
                        rows = compare(folder, model, tiled, manifest, args.conf)
                    for row in rows:
                        if writer is None:
                            writer = csv.DictWriter(f, fieldnames=list(row))
                            writer.writeheader()
                        writer.writerow(row)
                        if args.speed:
                            print(clip.name, model, tiled, row["frames"], row["throughput_fps"], flush=True)
                        elif row["conf"] == 0.25 or args.conf is not None:
                            print(folder.name, model, tiled, row["tp"], row["fp"], row["hit_tracks"], flush=True)
                    f.flush()


if __name__ == "__main__":
    main()
