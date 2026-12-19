"""R1768. Split the training objective between per-request and per-phase risks."""

import sys
from pathlib import Path

import numpy as np
import rtm_trust_cause_sensitivity as fit
import rtm_trust_cause_states_fit as paired
import torch

PATH = fit.reader.root / "rtm-autoresearch-1768-balanced.npz"
TIMES = fit.reader.root / "rtm-autoresearch-1768-times.json"


def weights(group):
    assert group.ndim == 1 and np.isin(group, range(5)).all()
    n = np.bincount(group, minlength=5)
    assert n.min() > 0
    w = 0.5 + 0.1 * len(group) / n[group]
    np.testing.assert_allclose(w.mean(), 1, rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        np.bincount(group, weights=w - 0.5) / len(w), 0.1, rtol=0, atol=1e-12
    )
    return torch.from_numpy(w)


def prepare(path):
    teacher = paired.teacher()
    phase = teacher["phase"].reshape(-1)
    assert len(phase) == 8192
    importance = weights(phase)
    print(np.bincount(phase), flush=True)
    doc, times = fit.prepare(path, importance)
    return doc | {
        "phase": phase,
        "teacher": teacher["teacher"],
        "importance": importance.numpy(),
    }, times


if __name__ == "__main__":
    torch.set_num_threads(4)
    doc, times = prepare(Path(sys.argv[1]))
    fit.io.save(doc, times, PATH, TIMES, 1768)
