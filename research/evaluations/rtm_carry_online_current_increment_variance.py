"""R3087–3092. Separate five-fit variation from the loss of a probability average."""

import json
import sys
from unittest.mock import patch

import numpy as np
import rtm_carry_online_current_increment_audit as audit
import torch

trial = audit.trial
frozen = trial.frozen


def predictions():
    values = []
    original = frozen.fold

    def collect(*args):
        v = original(*args)
        values.append(v.transpose(1, 3, 0, 2, 4))
        return v

    with patch.object(frozen, "fold", collect):
        items, key, doc = trial.seal.load()
    assert len(values) == 5
    p = np.stack(values)
    ref = doc["forecast"][:, :-1]
    np.testing.assert_allclose(p.mean(0), ref, rtol=0, atol=1e-14)
    return items, key, p, ref


def targets(items, key, data):
    truth = []
    for item in items:
        v = item["version"]
        path = trial.seal.target(v)
        assert trial.seal.sha(path) == data["sources"][str(v)]["sha256"]
        truth.append(trial.decode(item, trial.panel.b.fresh.read(path), key))
    y, phase = [np.concatenate(a) for a in zip(*truth, strict=True)]
    matched = np.array([e["matched"] for e in items], bool).reshape(256)
    return y, {
        "all": np.ones_like(y, bool),
        "matchedReturn": (phase == 3) & matched[:, None],
    }


def losses(p, ref, y, mask):
    assert mask.any()

    def reduce(arr):
        return (
            np.einsum("...hpt,p,ht->...", arr, trial.W, mask, optimize=True)
            / mask.sum()
        )

    individual = reduce((p - y[:, None, :]) ** 2)
    averaged = reduce((ref - y[:, None, :]) ** 2)
    variance = reduce(p.var(axis=0))
    np.testing.assert_allclose(
        individual.mean(axis=0), averaged + variance, rtol=0, atol=1e-12
    )
    return individual, averaged, variance


def decompose(individual, averaged, variance, i, j, expected):
    gains = individual[:, j] - individual[:, i]
    pooled = float(averaged[j] - averaged[i])
    diff = float(variance[i] - variance[j])
    residual = max(abs(pooled - expected), abs(gains.mean() + diff - pooled))
    assert residual < 1e-12
    return {
        "gains": gains.tolist(),
        "mean": float(gains.mean()),
        "published": expected,
        "varianceInternal": float(variance[i]),
        "varianceControl": float(variance[j]),
        "averagingGain": diff,
        "error": float(residual),
    }


def counts(rows):
    g = np.asarray([x["gains"] for x in rows])
    winner = np.asarray([x["published"] for x in rows]) > 0
    assert g.shape == (32, 5)
    return {
        "individualWins": (g > 0).sum(axis=0).tolist(),
        "allFive": int((g.min(axis=1) > 0).sum()),
        "bothSigns": int(((g.min(axis=1) < 0) & (g.max(axis=1) > 0)).sum()),
        "positiveMean": int((g.mean(axis=1) > 0).sum()),
        "publishedWins": int(winner.sum()),
        "flips": int(((g.mean(axis=1) > 0) != winner).sum()),
    }


def report(lock):
    assert trial.seal.sha(audit.RESULT) == lock
    data = json.loads(audit.RESULT.read_text())
    items, key, p, ref = predictions()
    assert key == data["seal"]
    y, masks = targets(items, key, data)
    tests = data["primary"]["contrasts"]
    rows = {}
    grouped = {k: [] for k in frozen.CONTROLS}
    for e, env in enumerate(("usual", "shifted")):
        s = slice(e * 128, (e + 1) * 128)
        for t, schedule in enumerate(frozen.SCHEDULES):
            for phase, mask in masks.items():
                metrics = losses(p[:, t, :, s], ref[t, :, s], y[s], mask[s])
                for name in frozen.CANDIDATES:
                    for k, other in zip(
                        frozen.CONTROLS, trial.controls(name), strict=True
                    ):
                        tag = f"{env}/{schedule}/{name}/{other}/{phase}"
                        rows[tag] = decompose(
                            *metrics,
                            trial.NAMES.index(name),
                            trial.NAMES.index(other),
                            tests[tag]["mean"],
                        )
                        grouped[k].append(rows[tag])
    assert set(rows) == set(tests) and len(rows) == 160
    return {
        "run": 3092,
        "source": lock,
        "fits": list(frozen.refit.prev.TRIALS),
        "counts": {k: counts(group) for k, group in grouped.items()},
        "maxError": max(x["error"] for x in rows.values()),
        "contrasts": rows,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))
