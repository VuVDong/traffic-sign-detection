"""Check temporal filtering without loading a camera, checkpoint or personal data."""
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from sequence import ProducerConsumerPipeline, Sequence


def frame(i, score, cls=22, offset=0):
    return SimpleNamespace(frame_idx=i, boxes=np.array([[offset, 0, offset+8, 8]], np.float32),
                           frame_bgr=np.zeros((16, 24, 3), np.uint8), scores=np.array([score]),
                           class_ids=np.array([cls]), t_post_ms=0., t_e2e_ms=0.)


def source(self, frames, stop_event=None):
    yield from frames


if __name__ == "__main__":
    pipe = Sequence.__new__(Sequence)
    probs = np.zeros((1, 83), np.float32)
    probs[0, 22] = .95
    pipe.verifier = SimpleNamespace(create_infer_request=lambda: SimpleNamespace(infer=lambda _: [probs]))

    def check(frames, expected):
        results = list(pipe.stream_frames(iter(frames)))
        assert [r.frame_idx for r in results] == [r.frame_idx for r in frames]
        assert [len(r.scores) for r in results] == expected

    with patch.object(ProducerConsumerPipeline, "stream_frames", source):
        check([frame(0,.7), frame(1,.15), frame(2,.15,30), frame(3,.15), frame(4,.15)], [1,1,0,1,0])
        check([frame(0,.7), frame(1,.15,offset=10)], [1,0])
        check([frame(0,.15), frame(1,.15), frame(2,.15)], [0,0,1])
        check([frame(0,.2,30), frame(1,.2,30), frame(2,.2,30)], [0,0,0])
        check([frame(0,.7,55), frame(1,.2,55), frame(2,.2,55)], [1,0,0])
        check([], [])
    print("Causal filtering, reset, matching, classification and lights OK")
