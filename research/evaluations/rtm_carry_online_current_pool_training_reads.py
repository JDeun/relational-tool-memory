"""R2747. Read frozen main and neutral writes on training inputs only."""

import sys
from pathlib import Path

import numpy as np
import rtm_carry_online_current_pool_intercepts_score as prev
import torch

policy = prev.previous
train = policy.train
model = prev.fit.model
PATH = prev.fit.PATH.with_name("rtm-autoresearch-2747-training-readouts.npz")
NEUTRAL = "7dc10c9578cd1808baefb64e2ca52a37b432367e4d65ac1ff05f42e74f0af176"
LABELS = ("main", "neutral")


def weights():
    assert model.sha(prev.fit.previous.PATH) == prev.fit.CONTROL
    assert model.sha(prev.fit.PATH) == NEUTRAL
    with np.load(prev.fit.previous.PATH) as m, np.load(prev.fit.PATH) as n:
        return np.stack([m["internal"], n["neutral_internal"]])


def inputs():
    assert model.sha(train.data.PATH) == train.old.SOURCE
    with np.load(train.data.PATH) as f:
        x = f["x"]
    assert x.shape == (128, 9, 4, 2, 8)
    return x


def run(path):
    x = inputs()
    w = weights()
    reader = model.net.Reader(path)
    before = reader.base.net.ordinary()
    rows = torch.from_numpy(x.reshape(-1, 2, 8))
    scores = []
    checks = []
    with torch.no_grad():
        for a in torch.from_numpy(w):
            checks.append(prev.fit.previous.joint.audit(reader, rows[::288], a))
            s = torch.cat(
                [
                    prev.fit.previous.joint.read(reader, b, a, "internal")
                    for b in rows.split(128)
                ]
            )
            assert s.isfinite().all()
            scores.append(s.numpy().reshape(128, 9, 4, 4))
    assert torch.equal(before, reader.base.net.ordinary())
    return {
        "writes": w,
        "scores": np.stack(scores),
        "checks": np.stack(checks),
        "source": np.array(train.old.SOURCE),
        "ordinary": np.array([6, 0]),
    }


if __name__ == "__main__":
    torch.set_num_threads(4)
    model.save(PATH, run(Path(sys.argv[1])))
