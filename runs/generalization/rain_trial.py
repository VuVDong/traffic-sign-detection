"""Experimental PA1 inference under rain. The main application does not import this module."""
from collections import deque
from pathlib import Path
import time

import cv2
import numpy as np

import phenikaa_eval as pe
from error_analysis import box_iou_matrix
from roadbuddy_video import CONF, MODEL, ProducerConsumerPipeline, load_export_manifest, verify
from sign_verifier import load_verifier, patch


def select(boxes, scores, classes, probs, past):
    if probs.shape != (len(boxes), 83) or not np.isfinite(probs).all():
        raise ValueError("Invalid verifier response")
    guess = probs.argmax(1)
    confident = (probs.max(1) >= .8) & ~np.isin(guess, (54, 55, 82))
    agree = confident & (guess == classes)
    ids = np.where(confident, guess, classes)
    values = np.sqrt(scores * np.clip(probs[np.arange(len(ids)), ids], 0, 1))
    keep = values >= CONF
    weak = np.flatnonzero(agree & ~keep)
    if len(weak):
        for prev, prev_ids in past:
            if len(prev):
                overlap = box_iou_matrix(boxes[weak], prev) >= .30
                keep[weak] |= (overlap & (classes[weak, None] == prev_ids)).any(1)
    past.append((boxes[agree], classes[agree]))
    idx = np.flatnonzero(keep)
    if len(idx) > 1:
        rect = boxes[idx].copy()
        rect[:, 2:] -= rect[:, :2]
        picked = cv2.dnn.NMSBoxes(rect.tolist(), values[idx].tolist(), 0., .5)
        idx = idx[np.asarray(picked, int).ravel()]
    return boxes[idx], values[idx], ids[idx]


class RainTrial(ProducerConsumerPipeline):
    def __init__(self):
        verify(MODEL, "513094e16ce97c6343603688e86d0a36bd8c760ef69c1f9e0e9374a33a3195df")
        manifest = load_export_manifest(MODEL)
        art = manifest["video_selected"]["artifacts"]["openvino_int8"]
        for field in ("path", "verifier_path"):
            for ext in ("xml", "bin"):
                verify(Path(art[field]).with_suffix("." + ext), art[f"{field}_{ext}_sha256"])
        self.crop_model = load_verifier(art.pop("verifier_path"))
        art.pop("reclassify")
        super().__init__("video_selected", "openvino_int8", .001, queue_size=1,
                         num_requests=6, manifest=manifest)

    def stream_frames(self, frame_source, stop_event=None):
        originals, past = deque(), deque(maxlen=5)
        clahe = cv2.createCLAHE(clipLimit=2, tileGridSize=(8, 8))

        def process():
            for frame in frame_source:
                if not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
                    raise ValueError("Expected uint8 BGR frame")
                start = time.perf_counter()
                h, w = frame.shape[:2]
                small = cv2.resize(frame, (960, round(960*h/w)), interpolation=cv2.INTER_AREA)
                image = cv2.merge([clahe.apply(ch) for ch in cv2.split(small)])
                originals.append((frame, (time.perf_counter()-start)*1000))
                yield image

        stream = super().stream_frames(process(), stop_event)
        try:
            for result in stream:
                start = time.perf_counter()
                frame, pre = originals.popleft()
                h, w = frame.shape[:2]
                boxes = result.boxes
                boxes[:, [0, 2]] *= w/960
                boxes[:, [1, 3]] *= h/result.frame_bgr.shape[0]
                lights = np.isin(result.class_ids, list(pe.LIGHTS))
                idx = ~lights & (np.min(boxes[:, 2:]-boxes[:, :2], axis=1) >= 3)
                if idx.any():
                    crops = np.stack([patch(frame, b) for b in boxes[idx]])
                    p = self.crop_model([crops])[0]
                else:
                    p = np.empty((0, 83), np.float32)
                b, s, c = select(boxes[idx], result.scores[idx], result.class_ids[idx], p, past)
                keep = lights & (result.scores >= CONF)
                result.frame_bgr = frame
                result.boxes = np.concatenate((b, boxes[keep]))
                result.scores = np.concatenate((s, result.scores[keep]))
                result.class_ids = np.concatenate((c, result.class_ids[keep]))
                result.t_pre_ms += pre
                elapsed = (time.perf_counter()-start)*1000
                result.t_post_ms += elapsed
                result.t_e2e_ms += pre + elapsed
                yield result
        finally:
            stream.close()
