"""R2426. Read frozen post-verification scores on the training set only."""

import sys
from pathlib import Path

import numpy as np
import rtm_carry_online_current_trust_port as port
import rtm_carry_online_current_trust_score as old
import torch

model = port.model
PATH = port.DATA.with_name("rtm-autoresearch-2426-train.npz")


def prepare(path):
    (x, _, _), _, _ = old.fit.load(port.INPUT)
    assert model.sha(port.WEIGHTS) == port.LOCK
    reader = model.net.Reader(path)
    before = reader.base.net.ordinary()
    with np.load(port.WEIGHTS) as f:
        stored = {k: f[k] for k in old.fit.FIT}
        old.fit.predict(reader, stored, x)
        for k in ("linearized_matrix", "mixed_matrix"):
            np.testing.assert_array_equal(stored[k], f[k])
    assert before.shape == (6, 248320) and torch.equal(
        before, reader.base.net.ordinary()
    )
    return {
        "input": np.array(port.INPUT),
        "weights": np.array(port.LOCK),
        "names": np.array(old.fit.READ),
        "ordinary": np.array([6, 0]),
        "checks": stored["checks"],
        "scores": stored["scores"],
    }


if __name__ == "__main__":
    torch.set_num_threads(4)
    model.save(PATH, prepare(Path(sys.argv[1])))
