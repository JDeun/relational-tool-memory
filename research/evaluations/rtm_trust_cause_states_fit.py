"""R1675. Add paired cause supervision only on the training archive."""

import sys
from pathlib import Path

import numpy as np
import rtm_trust_cause_interaction_fit as trial
import torch

fit, net, ARMS = trial.fit, trial.net, trial.ARMS
seal = fit.seal
PATH = seal.root / "rtm-autoresearch-1675-states.npz"
TIMES = seal.root / "rtm-autoresearch-1675-times.json"


def targets(visible, phase):
    assert phase.shape[:2] == (2, 2) and visible.shape == phase[:, 0].shape
    assert np.isin(phase, range(5)).all()
    hard = np.eye(4)[phase.clip(max=3)]
    return np.where(visible[:, None, ..., None], hard, hard.mean(1, keepdims=True))


def teacher():
    data = seal.fixed.direct.data
    doc = net.base.b.fresh.read(data.PATH)
    assert seal.digest(doc) == seal.fixed.direct.SOURCE
    visible, phase, key = data.source.prior.teacher.pairing()
    assert phase.shape == (2, 2, 4, 8, 64) and key == doc["training"]
    assert not visible[1].any() and not phase[1].any()
    assert (np.diff(visible.astype(int), axis=-1) >= 0).all()
    x = np.asarray(doc["train"]["x"]).reshape(*phase.shape, 16)
    np.testing.assert_allclose(x[:, 0][~visible], x[:, 1][~visible], atol=1e-12, rtol=0)
    state = targets(visible, phase)
    np.testing.assert_array_equal(state[:, 0][~visible], state[:, 1][~visible])
    np.testing.assert_array_equal(state.sum(-1), np.ones_like(phase))
    soft = int((state.max(-1) < 1).sum())
    assert soft > 0
    print("shared ambiguous training rows", soft, flush=True, file=sys.stderr)
    return {
        "visible": visible,
        "phase": phase,
        "state": state.reshape(-1, 4),
        "teacher": np.array(key),
    }


if __name__ == "__main__":
    torch.set_num_threads(4)
    labels = teacher()
    doc, elapsed = fit.prepare(
        Path(sys.argv[1]),
        net.Reader,
        net.KINDS,
        ARMS,
        net.initial(),
        torch.from_numpy(labels["state"]),
    )
    np.testing.assert_allclose(
        doc["joint"][ARMS.index("no_episode")], doc["joint"][-1], atol=1e-10, rtol=0
    )
    fit.save(doc | labels, elapsed, PATH, TIMES, 1675)
