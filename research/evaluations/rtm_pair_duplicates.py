"""R869. Exact risk of repeated, possibly copied, provenance notices."""

from itertools import product

import numpy as np
import rtm_pair_confirm_trial as signed
import torch

pair = signed.pair


def panels():
    yield pair.load()
    s, key = signed.published()
    rows = []
    for v in signed.trial.COHORTS:
        entry = s["entries"][str(v)]
        arc = signed.b.fresh.read(signed.outcome_path(v))
        assert arc["seal"] == key and arc["run"] == v
        with signed.trial.active(v):
            y = signed.study.run.outcomes(arc | {"sealed": entry})
        rows.append((entry["pairs"], y[:, :8], entry["data"]["novel"]))
    yield tuple(map(np.stack, zip(*rows, strict=True)))


def law(bits, copy, error=0.2):
    assert 0 <= copy <= 1 and 0 < error < 0.5
    probs = np.where(np.asarray(bits)[None, :] == np.arange(2)[:, None], 1 - error, error)
    same = int(len(set(bits)) == 1)
    return (1 - copy) * probs.prod(-1) + copy * same * probs[:, 0]


def posterior(r, prob):
    a, b = prob
    assert a + b > 0
    return r * b / ((1 - r) * a + r * b)


def risk(pairs, y, copy):
    prior, off, on, r = np.moveaxis(pairs, 2, 0)
    target = y[:, None, :, None, None, :]
    assert np.all((r > 0) & (r < 1))
    np.testing.assert_allclose(off + r * (on - off), prior, rtol=0, atol=1e-12)
    losses = {}
    mass = np.zeros(2)
    for bits in product(range(2), repeat=3):
        prob = law(bits, copy)
        mass += prob
        if not prob.any():
            continue
        p = prob.reshape(1, 2, 1, 1, 1, 1)
        obs = {"first": law(bits[:1], 0), "independent": law(bits, 0), "mixture": law(bits, 0.5), "informed": prob}
        pred = {k: off + posterior(r, v) * (on - off) for k, v in obs.items()}
        pred["ignore"] = prior
        for k, v in pred.items():
            losses[k] = losses.get(k, 0) + (p * (v - target) ** 2).mean((1, 3, 4, 5))
    np.testing.assert_allclose(mass, 1, rtol=0, atol=1e-12)
    return losses


def assess(pairs, y, novel):
    assert pairs.shape == (4, 2, 4, 32, 2, 2, 8) and y.shape == (4, 32, 8)
    left, right = risk(pairs, y, 0), risk(pairs, y, 1)
    np.testing.assert_allclose(left["informed"], left["independent"], rtol=0, atol=1e-12)
    np.testing.assert_allclose(right["informed"], right["first"], rtol=0, atol=1e-12)
    avg = {k: (left[k] + right[k]) / 2 for k in left}
    for k, v in risk(pairs, y, 0.5).items():
        np.testing.assert_allclose(v, avg[k if k != "informed" else "mixture"], rtol=0, atol=1e-12)
    results = {
        condition: {k: float(v.mean()) for k, v in values.items()}
        for condition, values in (("independent", left), ("copied", right), ("mixed", avg))
    }
    gains = {}
    for k in ("independent", "first", "ignore", "informed"):
        delta = avg[k] - avg["mixture"]
        gains[k] = {
            "mean": float(delta.mean()),
            "novel": float(delta[novel].mean()),
            "bounds": pair.audit.bootstrap(delta.reshape(4, 4, 8).mean(-1)),
        }
    passed = (
        all(gains[k]["mean"] >= 0.0002 and gains[k]["bounds"][0] > 0 for k in ("first", "independent"))
        and gains["ignore"]["novel"] >= 0
    )
    return {"brier": results, "gain": gains, "pass": passed}


if __name__ == "__main__":
    torch.set_num_threads(1)
    reports = {k: assess(*args) for k, args in zip(("827", "848"), panels(), strict=True)}
    signed.b.decoder.print_report(
        {
            "run": 869,
            "newTargets": 0,
            "heldTargets": 2048,
            "simulated": True,
            "panels": reports,
            "pass": all(r["pass"] for r in reports.values()),
        }
    )
