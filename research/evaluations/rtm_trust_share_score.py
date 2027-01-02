"""R1375. Sensitivity to shared records and to grouping by parser family."""

import json
from itertools import product

import numpy as np
import rtm_trust_local_interaction_score as score
import rtm_trust_share as study
import torch

data, b = study.data, study.data.b
prior = score.prior
SHARE = data.root / "rtm-autoresearch-1374-share.json"


def design(groups):
    ids = np.asarray(groups)
    assert ids.shape == (64, 2)
    np.testing.assert_array_equal(np.sort(ids.ravel()), np.arange(128))
    np.testing.assert_array_equal(ids[:, 0] // 16, ids[:, 1] // 16)
    ids = ids[np.argsort(ids[:, 0], kind="stable")].reshape(8, 8, 2)
    np.testing.assert_array_equal(
        ids[:, :, 0] // 16, np.arange(8)[:, None].repeat(8, 1)
    )
    return ids


def draws():
    rng = np.random.default_rng(137501)
    ids = rng.integers(0, 8, size=(50000, 8, 8))
    counts = np.zeros((50000, 8, 8), dtype=np.int8)
    for i in range(8):
        counts[:, :, i] = (ids == i).sum(2)
    return counts.reshape(50000, 64).astype(float) / 64


def audit(values, ids, counts):
    assert values.shape == (4, 32, 64)
    x = values.mean(-1).ravel()
    pair = x[ids].mean(2).ravel()
    family = x.reshape(4, 2, 16).mean(2)
    mean = family.mean(1)
    choices = np.array(list(product(range(4), repeat=4)))
    together = mean[choices].mean(1)
    a, c = (p[choices].mean(1) for p in family.T)
    separate = ((a[:, None] + c[None, :]) * 0.5).ravel()
    signs = np.array(list(product((-1, 1), repeat=4)))
    flipped = (signs * mean).mean(1)
    avg = float(mean.mean())
    for v in (together, separate, pair):
        assert abs(v.mean() - avg) < 1e-12

    def interval(v):
        return np.quantile(v, [0.025, 0.975]).tolist()

    return {
        "gain": avg,
        "paired": interval(counts @ pair),
        "family": interval(together),
        "stratified": interval(separate),
        "leaveOneOut": ((mean.sum() - mean) / 3).tolist(),
        "atLeast": int((flipped >= avg - 1e-14).sum()),
        "assignments": len(flipped),
        "familyMeans": family.tolist(),
    }


def report():
    links = json.loads(SHARE.read_bytes())
    assert not links["overlap"] and json.loads(json.dumps(study.report())) == links
    groups = links["trials"]["1347"]["components"]
    frozen = json.loads(
        (data.root / "rtm-autoresearch-1373-interaction.json").read_bytes()
    )
    assert frozen["model"] == score.LOCK
    outputs, ok = prior.check(score.fit.inputs())
    add, good, _ = score.compare(b.fresh.read(score.run.PATH), outputs)
    assert good and ok
    before, y, _, _ = prior.targets()
    arms = before | outputs | add
    counts = draws()
    summary = {}
    for label, i in (("usual", 0), ("shifted", 4)):
        sl = slice(i, i + 4)
        ids = design(
            [[a - i * 32, b - i * 32] for a, b in groups if i * 32 <= a < (i + 4) * 32]
        )
        costs = {k: (p[sl] - y[sl]) ** 2 for k, p in arms.items()}
        assert all(
            abs(v.mean() - frozen["panels"][label]["brier"][k]) < 1e-12
            for k, v in costs.items()
        )
        summary[label] = {
            main: {k: audit(costs[k] - costs[main], ids, counts) for k in controls}
            for main, controls in (
                ("posterior", ("force", "ignore", "half")),
                ("internal", ("off", "linear", "permuted")),
                ("interaction", ("off", "bilinear", "rolled")),
            )
        }
    return {
        "run": 1375,
        "heldTargets": 16384,
        "newTargets": 0,
        "model": score.LOCK,
        "links": data.digest(links),
        "seed": 137501,
        "panels": summary,
    }


if __name__ == "__main__":
    torch.set_num_threads(4)
    b.decoder.print_report(report())
