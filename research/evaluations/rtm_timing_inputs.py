"""R1111. Cross-fit time-of-onset on other domains before building model inputs."""

import argparse
from pathlib import Path

import numpy as np
import rtm_carry_timing as timing
import torch

prior = timing.study.prior
state = prior.state
b, digest = timing.b, timing.digest
PATH = state.root / "rtm-autoresearch-1111-inputs.json.gz"
TIMING = "26da96b14935ac7c2f96b7dee7c5cab0c3340ab12d50e8a75a8922ac87068a41"


def fit(log, excluded):
    assert log.shape == (128, 9) and excluded in (None, 0, 1, 2, 3)
    rows = log if excluded is None else log[np.arange(128) // 32 != excluded]
    weights, _ = prior.estimate(rows, prior.GROUPS["timing"])
    return timing.transfer(weights)


def replay(row, onset):
    before, _, after = state.kernel(row, np.zeros((len(onset), 64, 3)), onset=onset)
    for law in (before, after):
        assert law.min() >= 0
        np.testing.assert_allclose(law.sum((-1, -2)), 1, atol=1e-10, rtol=0)
    return before, after


def prepare(folder):
    original = b.fresh.read(state.aligned.controls.bundle)
    assert digest(original) == state.aligned.INPUT
    control = b.fresh.read(timing.PATH)
    assert digest(control) == TIMING
    reference = timing.sources()[0]["fit"]
    assert reference == prior.learn(folder)
    log = np.array(reference["logEvidence"])
    assert list(state.factors.history.versions) == [
        r["version"] for r in original["sets"]
    ]
    full = fit(log, None)
    assert full == control["fit"]["mixtures"]["prior_timing"]
    mixtures = [fit(log, i) for i in range(4)] + [full]
    errors = []
    rows = []
    for i, r in enumerate(original["sets"]):
        assert ("y" in r) == (i < 4)
        onset = prior.hazards(np.array([prior.components()[0], mixtures[min(i, 4)]]))
        records = prior.records(folder, i, i + 1)
        values = [replay(row, onset) for row in records]
        assert len(values) == 32
        new = r.copy()
        for name, u in zip(("before", "x"), zip(*values, strict=True), strict=True):
            legacy, changed = np.stack(u, axis=1)
            gap = float(abs(legacy - r[name]).max())
            assert gap < 1e-10, (i, name, gap)
            errors.append(gap)
            new[name] = changed.tolist()
        rows.append(new)
    held = np.asarray([r["x"] for r in rows[4:]]).reshape(3, 128, 64, 3, 2)
    gap = float(
        abs(held[..., 1].sum(-1) - control["predictions"]["prior_timing"]).max()
    )
    assert gap < 1e-10
    out = original | {
        "run": 1111,
        "source": digest(original),
        "sets": rows,
        "timing": TIMING,
        "legacyError": max(errors),
        "timingError": gap,
        "mixtures": mixtures,
    }
    assert all(set(r) == {"before", "x", "version"} for r in out["sets"][4:])
    return out


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, required=True)
    args = parser.parse_args()
    doc = prepare(args.folder)
    if not PATH.exists():
        b.fresh.write(PATH, doc)
    assert doc == b.fresh.read(PATH)
    print(digest(doc), doc["legacyError"], doc["timingError"])
