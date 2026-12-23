"""Compare OpenVINO CPU request counts using actual dashcam video, including decoding and queues."""
import argparse
import csv
from datetime import datetime
from pathlib import Path

import psutil

from inference_pipeline import ProducerConsumerPipeline


def measure(video, requests, queue_size, limit, *, model="yolo26n", tiled=False, manifest=None, conf=0.25):
    pipe = ProducerConsumerPipeline(model, "openvino_int8", async_ov=requests is not None, manifest=manifest,
                                    num_requests=requests, queue_size=queue_size, tiled=tiled, conf_thres=conf)
    pipe.process_video(video, max_frames=20, draw=False)
    proc = psutil.Process()
    battery = psutil.sensors_battery()
    start = peak = proc.memory_info().rss

    def sample(_, frame, total):
        nonlocal peak
        if frame % 10 == 0 or frame == total:
            peak = max(peak, proc.memory_info().rss)

    stats = pipe.process_video(video, max_frames=limit, draw=False, progress_cb=sample)
    if limit and stats["frames"] < limit:
        raise ValueError(f"{video}: expected at least {limit} frames")
    if stats["nreq"] != (requests or 1) or not 0 < stats["latency_p50_ms"] <= stats["latency_p95_ms"]:
        raise RuntimeError(f"Invalid measurement: {stats}")
    return dict(video=video.name, queue_size=queue_size, plugged=battery.power_plugged if battery else None, **stats,
                rss_start_mib=round(start/2**20, 1), rss_peak_mib=round(peak/2**20, 1),
                rss_end_mib=round(proc.memory_info().rss/2**20, 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("videos", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=0, help="0 processes each complete clip")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--confirm", type=int, choices=[1, 2, 3, 4, 6],
                        help="Compare a selected Async count (queue 1) to Async 6 (queue 16)")
    args = parser.parse_args()
    if args.frames < 0 or args.repeats < 1 or not all(p.is_file() for p in args.videos):
        parser.error("Expected readable videos, nonnegative frame limit and positive repeat count")
    if len({p.name for p in args.videos}) != len(args.videos):
        parser.error("Video filenames must be unique")
    configs = [(None, 1), (1, 1), (2, 1), (3, 1), (4, 1), (6, 1), (6, 16)]
    if args.confirm:
        configs = [(args.confirm, 1), (6, 16)]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", newline="", encoding="utf-8") as f:
        writer = None
        for rep in range(args.repeats):
            for i, video in enumerate(args.videos):
                offset = (i + (1 if args.confirm else 2) * rep) % len(configs)
                for n, q in configs[offset:] + configs[:offset]:
                    row = dict(run=rep + 1, measured_at=datetime.now().astimezone().isoformat(timespec="seconds"),
                               **measure(video, n, q, args.frames))
                    if writer is None:
                        writer = csv.DictWriter(f, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                    f.flush()
                    print(rep + 1, video.name, n or "sync", q, row["frames"],
                          round(row["throughput_fps"], 2), row["latency_p95_ms"], flush=True)


if __name__ == "__main__":
    main()
