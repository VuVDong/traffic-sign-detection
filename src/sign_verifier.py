"""OpenVINO crop agreement for the optional two-stage CPU model."""
import cv2
import numpy as np

from export_quantize import resolve_artifact_path

SIDE = 40


def patch(im, box):
    x, y, r, b = box
    dx, dy = (r - x) * .12, (b - y) * .12
    crop = im[max(0, int(y - dy)):round(b + dy), max(0, int(x - dx)):round(r + dx)]
    if not crop.size:
        raise ValueError(box)
    return cv2.resize(crop, (SIDE, SIDE), interpolation=cv2.INTER_LINEAR)


def load_verifier(path):
    if not path:
        return None
    import openvino as ov

    return ov.Core().compile_model(str(resolve_artifact_path(path)), "CPU",
                                   {"PERFORMANCE_HINT": "LATENCY", "INFERENCE_NUM_THREADS": 1})


def rescore(frame, boxes, scores, ids, verifier, threshold, *, reclassify=False):
    """Combine scores, optionally correcting confident sign classes. Lights bypass both steps."""
    lights = (ids == 54) | (ids == 55)
    idx = np.flatnonzero(~lights & (np.min(boxes[:, 2:] - boxes[:, :2], axis=1) >= 3))
    final = np.where(lights, scores, 0.)
    if idx.size:
        crops = np.stack([patch(frame, boxes[i]) for i in idx])
        probs = verifier.create_infer_request().infer({0: crops})[0]
        if probs.shape != (len(idx), 83) or not np.isfinite(probs).all() or np.any((ids[idx] < 0) | (ids[idx] >= 82)):
            raise ValueError("Invalid sign classifier output or class ID")
        if reclassify:
            guess = probs.argmax(axis=1)
            change = (probs.max(axis=1) >= .8) & ~np.isin(guess, (54, 55, 82))
            ids = ids.copy()
            ids[idx[change]] = guess[change]
        final[idx] = np.sqrt(scores[idx] * np.clip(probs[np.arange(len(idx)), ids[idx]], 0, 1))
    keep = np.flatnonzero(final >= threshold)
    if reclassify:
        signs = keep[~lights[keep]]
        if len(signs) > 1:
            # Several detector classes can now designate the same sign.
            rects = boxes[signs].copy()
            rects[:, 2:] -= rects[:, :2]
            picked = cv2.dnn.NMSBoxes(rects.tolist(), final[signs].tolist(), 0., .5)
            keep = np.concatenate((keep[lights[keep]], signs[np.asarray(picked, dtype=int).ravel()]))
    keep = keep[np.argsort(-final[keep], kind="stable")]
    return boxes[keep], final[keep], ids[keep]
