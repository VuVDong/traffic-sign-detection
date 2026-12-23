"""Match ROI detections back to full-frame annotations, then time both modes."""
import csv
import hashlib
import sys
from collections import deque
from pathlib import Path

import numpy as np
import psutil

from road_band import WORK, ROOT, NAME, band
from evaluate_dashcam import DATA, COURSE_DATA, images, load_sample, score
from inference_pipeline import ProducerConsumerPipeline, load_export_manifest

CONF = .275
FULL = "video_selected"


class BandPipeline(ProducerConsumerPipeline):
    def stream_frames(self, frame_source, stop_event=None):
        originals = deque()

        def crops():
            for frame in frame_source:
                img, top = band(frame)
                originals.append((frame, top))
                yield img

        stream = super().stream_frames(crops(), stop_event)
        try:
            for res in stream:
                frame, top = originals.popleft()
                res.boxes[:, [1, 3]] += top
                res.frame_bgr = frame
                yield res
        finally:
            stream.close()


def build(name):
    manifest = load_export_manifest(WORK / "video_selected.json")
    full = manifest[FULL]
    if name == NAME:
        candidate = load_export_manifest(WORK / "export" / NAME / "export_manifest.json")[NAME]
        assert candidate["source_sha256"] == full["source_sha256"]
        art = candidate["artifacts"]["openvino_int8"]
        ref = full["artifacts"]["openvino_int8"]
        for key in ("verifier_path", "verifier_path_xml_sha256", "verifier_path_bin_sha256", "reclassify"):
            art[key] = ref[key]
        manifest[name] = candidate
    art = manifest[name]["artifacts"]["openvino_int8"]
    for k in ("path", "verifier_path"):
        for ext in ("xml", "bin"):
            path = Path(art[k]).with_suffix("." + ext)
            assert hashlib.sha256(path.read_bytes()).hexdigest() == art[f"{k}_{ext}_sha256"]
    cls = BandPipeline if name == NAME else ProducerConsumerPipeline
    return cls(name, "openvino_int8", CONF, queue_size=1, num_requests=6, manifest=manifest)


def evaluate(pipe):
    for folder in (COURSE_DATA, DATA):
        frames, labels = load_sample(folder)
        predictions = {}
        for j, res in enumerate(pipe.stream_frames(images(frames, folder))):
            assert res.frame_idx == j and res.frame_bgr.shape == (720, 1280, 3)
            assert np.all((res.boxes[:, 1] >= 108) & (res.boxes[:, 3] <= 576))
            predictions[frames[j]["image"]] = np.column_stack((res.boxes, res.class_ids, res.scores)).tolist()
        assert len(predictions) == len(frames)
        for small in (False, True):
            stats = score(list(labels), labels, predictions, False, conf=CONF, small=small)
            counts = {k:v for k,v in stats.items() if not k.startswith("map")}
            print(folder.name, small, counts, flush=True)
            yield dict(model=NAME, sample=folder.name, conf=CONF, small=small, **counts)


def benchmark(pipes):
    demo = ROOT / "reports/demo"
    videos = [demo / "course/course_046-056s.mp4", demo / "dashcam/MOVI0024_031-045s.mp4"]
    for repeat in range(2):
        for i, path in enumerate(videos):
            for name in ([FULL, NAME] if (i + repeat) % 2 == 0 else [NAME, FULL]):
                pipe = pipes[name]
                busy = psutil.cpu_percent(interval=.5)
                battery = psutil.sensors_battery()
                pipe.process_video(path, max_frames=20, draw=False)
                stats = pipe.process_video(path, draw=False)
                assert stats["frames"] == (300, 293)[i]
                print(repeat, name, path.name, stats["throughput_fps"], stats["latency_p95_ms"], flush=True)
                yield dict(repeat=repeat, video=path.name, busy_before=busy,
                           plugged=battery.power_plugged if battery else None, **stats)


def save(path, rows):
    with path.open("x", newline="", encoding="utf8") as f:
        for i, row in enumerate(rows):
            if not i:
                writer = csv.DictWriter(f, fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
            f.flush()


if __name__ == "__main__":
    assert band(np.zeros((720, 1)))[0].shape[0] == 468
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "reports/benchmark"
    out.mkdir(exist_ok=True, parents=True)
    pipes = {name: build(name) for name in (NAME, FULL)}
    save(out / "band_dev.csv", evaluate(pipes[NAME]))
    save(out / "band_speed.csv", benchmark(pipes))
