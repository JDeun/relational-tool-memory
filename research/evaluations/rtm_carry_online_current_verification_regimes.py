"""R2770–2774. Rebuild target-free conditional moments on four earlier panels."""

import json
import sys
from unittest.mock import patch

import numpy as np
import rtm_carry_online_current_boundary_regimes as reference
import rtm_carry_online_current_verification_cohorts as cohorts
import torch

TRIALS = cohorts.TRIALS
PATHS = {
    n: cohorts.ROOT / f"rtm-autoresearch-{2771 + i}-regimes.npz"
    for i, n in enumerate(list(TRIALS)[:-1])
}
PATHS[2739] = reference.PATH
model = reference.source.model


def inputs(n):
    m = TRIALS[n]
    source = m.seal.read.data if m in (cohorts.recall, cohorts.trust) else m.frozen.data
    meta = json.loads(m.seal.SEAL.read_text())
    for file in (source.PATH, m.frozen.PATH, m.panel.PATH, m.seal.read.PATH):
        assert meta["files"][str(file.resolve().relative_to(m.seal.REPO))] == model.sha(
            file
        )
    with (
        np.load(source.PATH) as f,
        np.load(m.frozen.PATH) as doc,
        np.load(m.seal.read.PATH) as r,
    ):
        alarm = r["scores"][0] if m is cohorts.recall else r["alarm"]
        expected = cohorts.checked(m, f, doc, alarm)
        d = {k: f[k] for k in ("x", "steps", "base", "verified", "grid", "flips")}
        stops = doc["stop"]
    x, j, _ = reference.source.data.features(d["x"], d["grid"], d["steps"], d["flips"])
    h, p = np.indices(j.shape[:2])
    for t, stop in enumerate(stops):
        sel = j[h, p, stop]
        after = np.arange(64) >= d["steps"][h, stop, None] + 2
        actual = np.where(after, d["verified"][h, p, sel], d["base"])
        np.testing.assert_array_equal(actual, expected[t + 1])
    if n == 2739:
        with np.load(reference.source.PATH) as f:
            np.testing.assert_array_equal(f["x"], x)
            np.testing.assert_array_equal(f["j"], j)
    return d, stops, x, j, model.sha(source.PATH)


def verify(n, d, j, key):
    with np.load(PATHS[n]) as doc:
        if n == 2739:
            reference.verify(doc, d, j)
        else:
            assert key == str(doc["input"]) and int(doc["trial"]) == n
            np.testing.assert_array_equal(doc["j"], j)
            c = doc["checks"]
            assert c.shape == (5,) and c[:3].max() < 1e-11 and c[3] > 0 and c[4] < 1e-10
            s = doc["stats"]
            assert s.shape == (256, 9, 4, 64, 4)
            reference.reg.validate(s, d["base"][:, :, None], reference.baseline(d, j))
            count, err = reference.reg.prior.hull.score.trial.prefix.audit(
                s.swapaxes(2, 3).reshape(256, 9, 64, 16), d["steps"], d["flips"]
            )
            assert count == c[3] and err == c[4]
        return doc["stats"]


def prepare(n):
    assert n in PATHS and n != 2739 and not PATHS[n].exists()
    d, _, _, j, key = inputs(n)
    with patch.object(reference, "panel", TRIALS[n].panel):
        stats, checks = reference.reg.collect(
            reference.rows(), d["steps"], d["flips"], j, reference.baseline(d, j)
        )
    model.save(
        PATHS[n],
        {
            "input": np.array(key),
            "trial": np.array(n),
            "checks": np.array(checks),
            "stats": stats,
            "j": j,
        },
    )
    np.testing.assert_array_equal(verify(n, d, j, key), stats)


if __name__ == "__main__":
    torch.set_num_threads(1)
    prepare(int(sys.argv[1]))
