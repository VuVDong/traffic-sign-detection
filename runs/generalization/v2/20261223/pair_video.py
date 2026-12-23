"""Time the frozen 23/24 rule on a reviewed wet-road clip, in both orders."""
import csv
import json
import sys
from datetime import datetime
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil

sys.path.insert(0, "runs/generalization")
import roadbuddy_video as video
from sequence import Sequence
from sign_verifier import load_verifier, patch

HERE = Path(__file__).parent


class Pair(Sequence):
    def __init__(self):
        super().__init__()
        xml = video.MODEL.parent / "verifier_contrast/classifier.xml"
        video.verify(xml, "9ac090ee20120dfbfee0c4c8ae9a5b425718375ee089392cc56639cfac6cf622")
        video.verify(xml.with_suffix(".bin"), "34fce97da0692c8bd5a6203a8bab7b339a7d28b20bf1584b52f8bb156bf13f5b")
        self.contrast = load_verifier(xml.resolve())

    def stream_frames(self, frame_source, stop_event=None):
        stream = super().stream_frames(frame_source, stop_event)
        try:
            for result in stream:
                idx = np.flatnonzero(np.isin(result.class_ids, [23, 24]))
                if len(idx):
                    crops = np.stack([patch(result.frame_bgr, result.boxes[i]) for i in idx])
                    probs = self.contrast([crops])[0]
                    if probs.shape != (len(idx), 83) or not np.isfinite(probs).all():
                        raise ValueError("Invalid contrast verifier output")
                    other = np.where(result.class_ids[idx] == 23, 24, 23)
                    change = (probs.argmax(1) == other) & (probs.max(1) >= .80)
                    result.class_ids[idx[change]] = other[change]
                yield result
        finally:
            stream.close()


def main():
    ledger = video.DATA / "roadbuddy_video_a/sources.csv"
    video.verify(ledger, "bbeefa59aaffcb6ae5d6883ede42ad78b33a7d0c8c2d6757d76c55063384ab1d")
    frames, _ = video.load_routes(video.ROAD_DATA)
    rows = [r for r in frames if r["image"].startswith("rb310_")]
    with ledger.open(encoding="utf-8-sig", newline="") as f:
        entry = next(r for r in csv.DictReader(f) if r["video"] == rows[0]["video"])
    assert len(rows) == 7 and entry["group"] == "wet_road" and int(entry["frames"]) == 270
    expected = json.loads((HERE / "vision/predictions.json").read_text())["a"]
    assert expected["sequence"]["rb310_6.png"] != expected["pair"]["rb310_6.png"]
    t = perf_counter()
    pa1 = video.ProducerConsumerPipeline("video_selected", "openvino_int8", video.CONF,
                                        manifest=video.load_export_manifest(video.MODEL), num_requests=6, queue_size=1)
    t1 = perf_counter()
    pair = Pair()
    builds = {"pa1": t1-t, "pair": perf_counter()-t1}
    speeds = {"pa1": [], "pair": []}
    out = HERE / datetime.now().strftime("pair_%Y%m%d_%H%M%S.csv")
    print(out, flush=True)
    with out.open("x", encoding="utf-8", newline="") as f:
        order = [("pa1", pa1), ("pair", pair)]
        for rep in range(1, 5):
            for mode, pipe in order:
                if not psutil.sensors_battery().power_plugged:
                    raise RuntimeError("AC power required")
                pred = {}
                process = psutil.Process()
                process.cpu_percent()
                result = video.run_clip(pipe, entry, rows, pred, video.ROAD_DATA)
                result["process_cpu_including_warmup"] = process.cpu_percent() / psutil.cpu_count()
                assert result["plugged"] and psutil.sensors_battery().power_plugged and len(pred) == 7
                for name, boxes in pred.items():
                    signs = [b for b in boxes if b[4] not in (54, 55)]
                    np.testing.assert_allclose(signs, expected[mode][name], rtol=0, atol=.001)
                speeds[mode].append(result["fps"])
                data = dict(rep=rep, mode=mode, build_s=builds[mode], **result)
                if rep == 1 and mode == "pa1":
                    writer = csv.DictWriter(f, fieldnames=list(data))
                    writer.writeheader()
                writer.writerow(data)
                f.flush()
                print(rep, mode, result["fps"], result["p95_ms"], flush=True)
            order.reverse()
            if rep == 2 and all(max(s) <= 1.1*min(s) for s in speeds.values()):
                break


if __name__ == "__main__":
    main()
