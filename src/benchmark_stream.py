"""Repeat CPU measurements with and without queues, separately from the historical matrix."""

import time
from datetime import datetime

import cv2
import numpy as np
import pandas as pd

from inference_pipeline import ROOT_DIR, ProducerConsumerPipeline, build_cpu_runner, run_image_inference


def measure_ram(model, frames, asynchronous):
    level = "openvino_int8"
    if asynchronous:
        pipe = ProducerConsumerPipeline(model, level)
        list(pipe.stream_frames(iter(frames[:20])))
        starts = []

        def source():
            for frame in frames:
                starts.append(time.perf_counter())
                yield frame

        def latencies():
            for i, result in enumerate(pipe.stream_frames(source())):
                assert result.frame_idx == i, "Out-of-order result"
                yield (time.perf_counter() - starts[i]) * 1000
    else:
        runner, meta = build_cpu_runner(model, level)
        for frame in frames[:20]:
            run_image_inference(runner, frame, imgsz=meta["imgsz"])

        def latencies():
            for frame in frames:
                yield run_image_inference(runner, frame, imgsz=meta["imgsz"]).t_e2e_ms

    start = time.perf_counter()
    values = list(latencies())
    seconds = time.perf_counter() - start
    assert len(values) == len(frames)
    return dict(model=model, level=level, source="ram", mode="async" if asynchronous else "sync",
                nreq=pipe.num_requests if asynchronous else 1, frames=len(values), seconds=seconds,
                fps=len(values) / seconds, p50_ms=np.median(values), p95_ms=np.percentile(values, 95))


def main():
    paths = sorted((ROOT_DIR / "data/processed/test/images").glob("*.jpg"))[:500]
    frames = [cv2.imread(str(p)) for p in paths]
    if len(frames) != 500 or any(f is None for f in frames):
        raise ValueError("Expected 500 readable test images")
    video = ROOT_DIR / "reports/demo/vietnam_street_demo.mp4"
    output = ROOT_DIR / "reports/benchmark/stream_benchmark.csv"
    rows = []

    def record(row):
        assert row["frames"] > 0 and row["fps"] > 0 and 0 < row["p50_ms"] <= row["p95_ms"]
        rows.append(dict(run=rep, measured_at=datetime.now().astimezone().isoformat(timespec="seconds"), **row))
        print(rep, row, flush=True)

    for rep in range(1, 4):
        for model in ("yolo26n", "yolo26n_pa1v2_p2p5", "yolo11n", "yolo26s"):
            for asynchronous in (False, True):
                record(measure_ram(model, frames, asynchronous))
        for level in ("pytorch_fp32", "openvino_int8"):
            pipe = ProducerConsumerPipeline("yolo26n", level)
            list(pipe.stream_frames(iter(frames[:20])))
            stats = pipe.process_video(video, draw=False)
            assert stats["frames"] == 216, "Expected complete synthetic video"
            record(dict(model="yolo26n", level=level, source="mp4", mode="async" if pipe.use_async_ov else "sync",
                        nreq=pipe.num_requests, frames=stats["frames"], seconds=stats["wall_sec"],
                        fps=stats["throughput_fps"], p50_ms=stats["latency_p50_ms"], p95_ms=stats["latency_p95_ms"]))
            del pipe
    pd.DataFrame(rows).round(4).to_csv(output.with_suffix(".tmp"), index=False)
    output.with_suffix(".tmp").replace(output)


if __name__ == "__main__":
    main()
