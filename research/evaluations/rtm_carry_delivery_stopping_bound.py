"""R1932. One lookup, perfect history knowledge, no lookahead into delivery noise."""

import json

import numpy as np
import rtm_carry_delivery_stopping as study
import torch

LOCK = "3081d905ac8cfb0a05d6d2d08cda81b20b7a8433ac7657d4d49b71850d9a8b4d"
SCORE = "3ad3fe23811d74f75e390ce6b6837ce534e8bc1716cd0f4b6295ec8c06d8d852"
NAMES = ("latest", "impact", "any", "fixedTiming", "adaptive", "newest")
run = study.run


def solve(gains, q, ranks, locations):
    # Gains relative to no lookup include the entire suffix after a stop.
    # Thus waiting costs zero relative to the reference until the next decision.
    n = len(gains)
    child = q
    assert q.shape == (2**n,) and np.isclose(q.sum(), 1) and (q >= 0).all()
    for j in reversed(range(n)):
        k = 2 ** (j + 1)
        mass = q.reshape(-1, k).sum(0)
        if j < n - 1:
            np.testing.assert_allclose(
                child.reshape(2, k).sum(0), mass, rtol=0, atol=1e-14
            )
        child = mass
        x = gains[j]
        assert x.shape == (j + 1, len(q))
        payoff = (x * q).reshape(j + 1, -1, k).sum(1)
        best = payoff.max(0)
        loc = locations[j]
        assert (
            not np.ptp(loc.reshape(-1, k), axis=0).any()
            and 0 <= loc.min() <= loc.max() <= j
        )
        now = payoff[loc[:k], np.arange(k)]
        options = np.stack([payoff[j], now, best, best, now, payoff[j]])
        if j == n - 1:
            value = options
        else:
            wait = value.reshape(len(NAMES), 2, k).sum(1)
            value = np.maximum(options, wait)
            forced = ranks <= j
            assert not np.ptp(forced.astype(int).reshape(2, -1, k), axis=1).any()
            value[3:] = np.where(forced[[0, 0, 1], :k], options[3:], wait[3:])
    result = value.sum(1)
    assert result[2] + 1e-12 >= max(result)
    assert result[3] + 1e-12 >= result[4] and result[1] + 1e-12 >= result[4]
    assert result[0] + 1e-12 >= result[5]
    return result


def suffix(base, p, i, outcome):
    # Index by received word. The original is only used to grade simulated queries.
    ts = base["steps"][i]
    idx = run.indices(ts, base["offsets"][i], 0)
    flips = base["original"][i] ^ run.IDS
    conditional = p[
        np.arange(8)[:, None, None], run.MASKS[flips].T[..., None], idx[None]
    ]
    old = (base["predictions"][-1, idx] - outcome) ** 2
    gain = old[None] - (conditional - outcome) ** 2
    total = gain[:, :, ::-1].cumsum(2)[:, :, ::-1]
    return [total[: j + 1, :, t] for j, t in enumerate(ts)], flips


def report():
    score = study.PATH.with_name("rtm-autoresearch-1931-stopping.json")
    assert study.tree.sha(study.PATH) == LOCK and study.tree.sha(score) == SCORE
    raw = json.loads(score.read_text())
    assert raw["source"] == LOCK
    ref = raw["rows"]["mixture"]["brier"]
    doc, base, p = study.verify()
    y = study.trial.prior.prev.source.direct.load()[3].reshape(384, 64)
    q = study.trial.scenarios()[-1]
    rows = []
    for i, (rank, slot) in enumerate(doc["decisions"]):
        gains, flips = suffix(base, p, i, y[i])
        values = solve(gains, q[flips], rank[[0, 3]], slot[4:])
        pred = study.forecast(base, p, i, rank[[0, 3]], slot[[0, 3]])
        loss = (pred - y[i]) ** 2
        np.testing.assert_allclose(
            values[4:], (loss[2] - loss[:2]).sum(2) @ q, rtol=0, atol=1e-12
        )
        rows.append(values)
    a = np.stack(rows) / 64
    for j, k in enumerate(NAMES[4:], 4):
        assert abs(a[:, j].mean() - (ref["mixture"] - ref[k])) < 1e-12
    results = {}
    for j, k in enumerate(NAMES):
        d = a[:, j] - a[:, 4]
        results[k] = {
            "brier": float(ref["mixture"] - a[:, j].mean()),
            "gain": float(d.mean()),
            "panels": d.reshape(3, 128).mean(1).tolist(),
        }
    return {
        "run": 1932,
        "source": LOCK,
        "score": SCORE,
        "development": True,
        "hindsight": True,
        "newTargets": 0,
        "events": int(y.size),
        "results": results,
        "predictionMet": min(results["any"]["panels"])
        >= 0.0005
        > min(results["fixedTiming"]["panels"]),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(), allow_nan=False, sort_keys=True, indent=2))
