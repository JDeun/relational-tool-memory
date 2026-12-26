"""R898. Use the estimated delivery error once for all four remaining predictions."""

import json

import numpy as np
import rtm_pair_trust_integral as exact
import torch

trial, b = exact.trial, exact.b
RATES = (0, 0.01, 0.05, 0.1, 0.5)


def decision(r, bit, e):
    q = exact.restore.revise(r, 1.0, 0.0, bit, e)
    threshold = np.where(bit, e, 1 - e)
    # Equal strength is defined by the inputs, before rounding the posterior division.
    tie = r == threshold
    np.testing.assert_allclose(q[tie], 0.5, atol=1e-14, rtol=0)
    q = np.where(tie, 0.5, q)
    accept = np.where(tie, r > 0.5, r > threshold)
    np.testing.assert_array_equal(np.where(q == 0.5, r > 0.5, q > 0.5), accept)
    return q, accept


def integrated(prior, t, off, on, y, law):
    pos = prior[:, None, :] * law[None, :, 1, None]
    neg = (1 - prior[:, None, :]) * law[None, :, 0, None]
    r = pos / (pos + neg)
    groups = {"return": r[:, :, 0] < 0.2, "withdraw": r[:, :, 0] > 0.8}
    r = r[:, :, 4:]
    flags = t[:, None, None]
    a = off[:, None, 4:]
    d = on[:, None, 4:] - a
    target = y[:, None, 4:]

    def loss(rate):
        return ((a + d * rate - target) ** 2).mean(-1)

    result = {}
    for key, selected in groups.items():
        weight = selected * law.T[t.astype(int)]
        result[key] = {"prob": weight.sum(1)}
    for e in RATES:
        soft, gate = decision(r, flags, e)
        reverse, other = decision(r, ~flags, e)
        if e == 0.5:
            np.testing.assert_allclose(soft, r, atol=1e-12, rtol=0)
            np.testing.assert_allclose(reverse, r, atol=1e-12, rtol=0)
        values = {
            "soft": (1 - e) * loss(soft) + e * loss(reverse),
            "gate": (1 - e) * loss(gate) + e * loss(other),
            "hard": (1 - e) * loss(flags) + e * loss(~flags),
            "ignore": loss(r),
        }
        for key, selected in groups.items():
            weight = selected * law.T[t.astype(int)]
            for name, v in values.items():
                result[key][e, name] = (weight * v).sum(1)
    return result


def summarize(rows):
    w = rows["prob"]
    rng = np.random.default_rng(89801)
    indices = np.arange(12)[None, :, None], rng.integers(4, size=(50000, 12, 4))
    trials = {}
    for e in RATES:
        summary = {
            k: float(rows[e, k].sum() / w.sum())
            for k in ("soft", "hard", "gate", "ignore")
        }
        trials[str(e)] = summary
    comparisons = {}
    for ref in ("hard", "ignore"):
        diff = rows[0.05, ref] - rows[0.05, "soft"]
        delta = np.divide(diff, w, out=np.zeros_like(w), where=w > 0)
        comparisons[ref] = exact.resample_ratio(w, delta, indices)[0]
    assert abs(trials["0"]["hard"] - trials["0"]["soft"]) <= 1e-12
    assert abs(trials["0.5"]["ignore"] - trials["0.5"]["soft"]) <= 1e-12
    return {
        "brier": trials,
        "primary": comparisons,
        "pass": all(
            min(v["panels"]) > 0 and v["bounds"][0] > 0 for v in comparisons.values()
        ),
    }


def report():
    x, t, y = exact.restore.error.data()
    prior, err = exact.unnoticed(x)
    _, off, on, _ = trial.choice.decode(x)
    law = exact.distribution()
    pieces = []
    for j in range(0, 384, 8):
        idx = slice(j, j + 8)
        args = [a.reshape(384, 8)[idx] for a in (off, on, y)]
        pieces.append(integrated(prior[idx], t.ravel()[idx], *args, law))
    previous = json.loads(
        (trial.ROOT / "rtm-autoresearch-897-integral.json").read_bytes()
    )
    results = {}
    for key in ("return", "withdraw"):
        rows = {k: np.concatenate([v[key][k] for v in pieces]) for k in pieces[0][key]}
        report = summarize(rows)
        earlier = previous["groups"][key]
        assert abs(rows["prob"].sum() - earlier["expectedCount"]) <= 1e-10
        for rate in ("0.01", "0.05", "0.1"):
            cost = report["brier"][rate]["hard"] - report["brier"]["0"]["hard"]
            np.testing.assert_allclose(
                cost,
                earlier["gain"]["mean"] - earlier["hardGain"][rate],
                atol=1e-12,
                rtol=0,
            )
        results[key] = report
    return {
        "run": 898,
        "heldTargets": 3072,
        "newTargets": 0,
        "simulatedNotices": True,
        "maxStateError": err,
        "groups": results,
        "pass": all(r["pass"] for r in results.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report())
