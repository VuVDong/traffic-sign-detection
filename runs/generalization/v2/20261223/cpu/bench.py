"""Run at the project root on AC power. V1 source, artifacts and clips stay read-only."""
import csv
import gc
import hashlib
import json
import sys
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path
from time import perf_counter as clock
from unittest.mock import patch

import cv2
import numpy as np
import openvino as ov
import psutil

sys.path.insert(0, "src")
import inference_pipeline as ip
from export_quantize import letterbox_bgr

CLIP = Path("reports/demo/course/course_046-056s.mp4")
MODEL = Path("runs/generalization/video_selected.json")
N = 150
CASES = [("normal", 6, 1), ("shared", 6, 1), ("bgr8", 6, 1), ("bgr8", 4, 1), ("bgr8", 6, 4)]
READ_MODEL = ov.Core.read_model


def read_bgr(core, path):
    prep = ov.preprocess.PrePostProcessor(READ_MODEL(core, path))
    fmt = ov.preprocess.ColorFormat
    prep.input().tensor().set_element_type(ov.Type.u8).set_layout(ov.Layout("NHWC")).set_color_format(fmt.BGR)
    prep.input().model().set_layout(ov.Layout("NCHW"))
    prep.input().preprocess().convert_color(fmt.RGB).convert_element_type(ov.Type.f32).scale(255.)
    return prep.build()


def bgr(frame, imgsz):
    padded, scale, x, y = letterbox_bgr(frame, imgsz, 114)
    return padded[None], scale, x, y


class SharedQueue(ov.AsyncInferQueue):
    def start_async(self, inputs, userdata):
        # Keep the original array alive until its own callback, even with reordered completion.
        super().start_async(inputs, (userdata, inputs), share_inputs=True)

    def set_callback(self, callback):
        super().set_callback(lambda req, pair: callback(req, pair[0]))


def plugged():
    battery = psutil.sensors_battery()
    if not battery or not battery.power_plugged:
        raise RuntimeError("AC power required")
    return battery.percent


def measure(mf, mode, req, q, rep):
    battery = plugged()
    with ExitStack() as ctx:
        # Restrict changes to this process and restore all V1 entry points between runs.
        if mode != "normal":
            ctx.enter_context(patch.object(ov, "AsyncInferQueue", SharedQueue))
        if mode == "bgr8":
            ctx.enter_context(patch.object(ov.Core, "read_model", read_bgr))
            ctx.enter_context(patch.object(ip, "preprocess_bgr_frame", bgr))
        t = clock()
        pipe = ip.ProducerConsumerPipeline("video_selected", "openvino_int8", conf_thres=.275,
                                          queue_size=q, manifest=mf, num_requests=req)
        build = clock() - t
        assert pipe.reclassify and pipe.verifier is not None and pipe.imgsz == [544, 960]
        assert pipe._ov_compiled.input().element_type == (ov.Type.u8 if mode == "bgr8" else ov.Type.f32)
        t = clock()
        pipe.process_video(CLIP, max_frames=20, draw=False)
        warm = clock() - t
        before = psutil.cpu_percent(.5)
        for _ in range(5):
            if before < 30:
                break
            before = psutil.cpu_percent(.5)
        cap = cv2.VideoCapture(str(CLIP))
        starts, latency, preds, pre = [], [], [], []

        def feed():
            for i in range(N):
                starts.append(clock())
                ok, frame = cap.read()
                if not ok:
                    raise OSError(f"Cannot decode frame {i}")
                yield frame

        stream = pipe.stream_frames(feed())
        process = psutil.Process()
        try:
            psutil.cpu_percent()
            process.cpu_percent()
            t = clock()
            for r in stream:
                assert r.frame_idx == len(latency)
                latency.append(1000 * (clock() - starts[r.frame_idx]))
                pre.append(r.t_pre_ms)
                preds.append((r.boxes, r.scores, r.class_ids))
            elapsed = clock() - t
            proc_cpu = process.cpu_percent() / psutil.cpu_count()
            cpu = psutil.cpu_percent()
        finally:
            stream.close()
            cap.release()
        assert len(starts) == len(preds) == N
        row = dict(rep=rep, mode=mode, requests=req, queue=q, frames=N, ac=True,
                   battery_start=battery, battery_end=plugged(), cpu_before=before, cpu_total=cpu,
                   cpu_process=proc_cpu, build_s=build, warm_s=warm, seconds=elapsed, fps=N / elapsed,
                   p95_ms=np.percentile(latency, 95), pre_ms=np.mean(pre),
                   boxes=sum(len(boxes) for boxes, _, _ in preds))
        return row, preds, latency


def draw_only(preds):
    names = ip.load_class_names()
    cap = cv2.VideoCapture(str(CLIP))
    times = []
    try:
        for p in preds:
            ok, frame = cap.read()
            assert ok
            t = clock()
            ip.draw_detections_vn(frame, *p, names)
            times.append(1000 * (clock() - t))
    finally:
        cap.release()
    return times


def main():
    plugged()
    mf = ip.load_export_manifest(MODEL)
    assert mf["video_selected"]["confidence"] == .275
    art = mf["video_selected"]["artifacts"]["openvino_int8"]
    clip_hash = hashlib.sha256(CLIP.read_bytes()).hexdigest()
    assert clip_hash == "30ddeca61402c661675444e42d16da51066beeca19ce1add2c65c02d76d32d8c"
    for key in ("path", "verifier_path"):
        for suffix in ("xml", "bin"):
            path = Path(art[key]).with_suffix("." + suffix)
            assert hashlib.sha256(path.read_bytes()).hexdigest() == art[f"{key}_{suffix}_sha256"]
    out = Path(__file__).parent / datetime.now().strftime("bench_%Y%m%d_%H%M%S")
    out.mkdir(exist_ok=False)
    print(out, flush=True)
    meta = dict(cpu=ov.Core().get_property("CPU", "FULL_DEVICE_NAME"), python=sys.version,
                ov=ov.__version__, opencv=cv2.__version__, numpy=np.__version__, psutil=psutil.__version__,
                clip_sha256=clip_hash, model_sha256=hashlib.sha256(MODEL.read_bytes()).hexdigest(),
                script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf8")
    base = None
    speeds = {case: [] for case in CASES}
    with (out / "timing.csv").open("x", newline="") as f, (out / "latency.csv").open("x", newline="") as l:
        latency_log = csv.writer(l)
        latency_log.writerow(["rep", "mode", "requests", "queue", "idx", "ms"])
        for rep in range(1, 5):
            for case in CASES if rep % 2 else reversed(CASES):
                gc.collect()
                print("Starting", rep, case, flush=True)
                row, preds, latency = measure(mf, *case, rep)
                if base is None:
                    base = preds
                row["different_frames"] = sum(not all(np.array_equal(x, y) for x, y in zip(a, b))
                                              for a, b in zip(base, preds))
                row["class_or_count_diff"] = sum(not np.array_equal(a[2], b[2]) for a, b in zip(base, preds))
                for k, field in enumerate(("max_box_px", "max_score_diff")):
                    row[field] = max((np.max(abs(a[k] - b[k])) for a, b in zip(base, preds)
                                      if len(a[k]) and len(a[k]) == len(b[k])), default=0)
                if rep == 1 and case == CASES[0]:
                    log = csv.DictWriter(f, fieldnames=row.keys())
                    log.writeheader()
                log.writerow(row)
                f.flush()
                latency_log.writerows([rep, *case, i, ms] for i, ms in enumerate(latency))
                l.flush()
                speeds[case].append(row["fps"])
                print(rep, case, round(row["fps"], 2), round(row["p95_ms"], 1),
                      "diff", row["different_frames"], "cpu", row["cpu_before"], flush=True)
            if rep == 2 and all(max(v) <= min(v) * 1.1 for v in speeds.values()):
                break
    plugged()
    times = draw_only(base)
    np.savetxt(out / "draw_ms.csv", times, header="ms", comments="")
    print("Draw mean/P95 ms", np.mean(times), np.percentile(times, 95), flush=True)
    plugged()


if __name__ == "__main__":
    main()
