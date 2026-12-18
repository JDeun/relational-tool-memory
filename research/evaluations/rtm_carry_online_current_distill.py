"""R2182. Recover the frozen internal adjustment on training prefixes only."""

import sys
from pathlib import Path

import numpy as np
import rtm_carry_online_current_threshold_delayed as previous
import torch

train = previous.train
model = previous.model
WEIGHTS = "39435ecc58d524942c6dfcfd74ecbc14a4a4f97ffd43d6396b1639741117fef2"
PATH = previous.PATH.with_name("rtm-autoresearch-2182-adjustment.npz")


def read(path, lock):
    assert model.sha(train.anchor.WEIGHTS) == WEIGHTS
    x, _, _, cut = train.anchor.load(lock)
    reader = model.net.Reader(path)
    before = reader.base.net.ordinary()
    with np.load(train.anchor.WEIGHTS) as w:
        assert (
            str(w["source"]) == lock
            and float(w["cut"]) == cut
            and float(w["scale"]) == reader.scale[False]
        )
        assert str(w["prompt"]) == model.net.base.PROMPT
        np.testing.assert_array_equal(w["ids"], model.net.base.IDS)
        a = torch.from_numpy(w["internal"])
    with torch.no_grad():
        rows = x.reshape(-1, 2, 8)
        probe = rows[torch.linspace(0, len(rows) - 1, 16).long()]
        checks = model.audit(reader, probe, a)
        scores = torch.cat(
            [model.read(reader, b, a, "internal") for b in rows.split(256)]
        ).reshape(128, 9, 8)
        assert scores.isfinite().all()
        assert before.shape == (6, 248320) and torch.equal(
            before, reader.base.net.ordinary()
        )
    return {
        "source": np.array(lock),
        "weights": np.array(WEIGHTS),
        "scores": scores.numpy(),
        "checks": checks,
        "ordinary": np.array([6, 0]),
    }


if __name__ == "__main__":
    torch.set_num_threads(4)
    model.save(PATH, read(Path(sys.argv[1]), sys.argv[2]))
