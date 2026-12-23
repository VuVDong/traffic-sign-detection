"""Isolated causal postprocessing. The selected PA1 manifest and the app stay unchanged."""
from collections import deque
from pathlib import Path
import time

import numpy as np
from roadbuddy_video import CONF, MODEL, ProducerConsumerPipeline, load_export_manifest, verify
from error_analysis import box_iou_matrix
from sign_verifier import patch

FLOOR = .12


class Sequence(ProducerConsumerPipeline):
    def __init__(self):
        verify(MODEL, "513094e16ce97c6343603688e86d0a36bd8c760ef69c1f9e0e9374a33a3195df")
        manifest = load_export_manifest(MODEL)
        art = manifest["video_selected"]["artifacts"]["openvino_int8"]
        for field in ("path", "verifier_path"):
            for ext in ("xml", "bin"):
                verify(Path(art[field]).with_suffix("." + ext), art[f"{field}_{ext}_sha256"])
        super().__init__("video_selected", "openvino_int8", FLOOR, queue_size=1,
                         num_requests=6, manifest=manifest)

    def stream_frames(self, frame_source, stop_event=None):
        past = deque(maxlen=3)
        source = super().stream_frames(frame_source, stop_event)
        try:
            for res in source:
                start = time.perf_counter()
                boxes, ids = res.boxes, res.class_ids
                strong = res.scores >= CONF
                keep = strong.copy()
                length = np.ones(len(ids), dtype=np.int32)
                # Only original high scores can prolong a weak detection.
                for age, (prev, classes, high, streak) in enumerate(past):
                    if not len(boxes) or not len(prev):
                        continue
                    same = (ids[:, None] == classes[None, :]) & (box_iou_matrix(boxes, prev) >= .30)
                    keep |= (same & high).any(axis=1)
                    if age == 0:
                        length += (same * streak).max(axis=1)
                lights = (ids == 54) | (ids == 55)
                keep[lights] = strong[lights]
                check = np.flatnonzero((length >= 3) & ~keep & ~lights)
                if len(check):
                    crops = np.stack([patch(res.frame_bgr, boxes[i]) for i in check])
                    p = self.verifier.create_infer_request().infer({0:crops})[0]
                    if p.shape != (len(check), 83) or not np.isfinite(p).all():
                        raise ValueError("Invalid verifier response")
                    keep[check] = p[np.arange(len(check)), ids[check]] >= .8
                past.appendleft((boxes, ids, strong, length))
                res.boxes, res.scores, res.class_ids = boxes[keep], res.scores[keep], ids[keep]
                elapsed = (time.perf_counter() - start)*1000
                res.t_post_ms += elapsed
                res.t_e2e_ms += elapsed
                yield res
        finally:
            source.close()
