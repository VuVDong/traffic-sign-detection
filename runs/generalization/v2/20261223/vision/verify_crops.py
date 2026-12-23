"""Verify only cached development proposals on reviewed frames. Run from the project root."""
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path[:0] = ['src', 'runs/generalization']
from evaluate_dashcam import COURSE_DATA, DATA, images, load_sample
from roadbuddy_video import verify, MODEL, load_export_manifest
from sign_verifier import load_verifier, patch

cv2.setNumThreads(1)
verify(MODEL, "513094e16ce97c6343603688e86d0a36bd8c760ef69c1f9e0e9374a33a3195df")
art = load_export_manifest(MODEL)['video_selected']['artifacts']['openvino_int8']
main = Path(art['verifier_path'])
other = MODEL.parent / 'verifier_contrast/classifier.xml'
for xml, digest in [(main, art['verifier_path_bin_sha256']),
                    (other, '34fce97da0692c8bd5a6203a8bab7b339a7d28b20bf1584b52f8bb156bf13f5b')]:
    verify(xml, art['verifier_path_xml_sha256'])
    verify(xml.with_suffix('.bin'), digest)
models = [load_verifier(path.resolve()) for path in (main, other)]
output = {}
with np.load(MODEL.parent / 'dev_sequence_scores.npz') as archive:
    source = dict(archive)
for folder in (COURSE_DATA, DATA):
    rows, _ = load_sample(folder)
    for row, im in zip(rows, images(rows, folder)):
        det = source[row['video']]
        idx = np.flatnonzero((det[:, 0] == int(row['frame_index_0'])) & ~np.isin(det[:,5], [54,55]))
        if not idx.size:
            continue
        crops = np.stack([patch(im, box) for box in det[idx,1:5]])
        a, b = (model([crops])[0] for model in models)
        assert a.shape == b.shape == (len(idx),83)
        assert np.isfinite(a).all() and np.isfinite(b).all()
        output[row['image']] = np.column_stack([idx, a[np.arange(len(idx)),det[idx,5].astype(int)], b.argmax(1), b.max(1)])
    print(folder.name, len(rows), 'done', flush=True)
with (Path(__file__).parent / 'verification.npz').open('xb') as f:
    np.savez(f, **output)
print('Saved', len(output), 'frames with proposals', sum(len(v) for v in output.values()), 'boxes')
