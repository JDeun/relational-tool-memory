"""R1962. Optimize sibling-coupled timing under an open two-unit radius."""

import json

import numpy as np
import rtm_carry_delivery_paired_score as study
import torch

model = study.model
data = study.data
SCORE = "d9424bba39ab5ae7e6a974070c7784b4818113425e64d46fd2808abdfbfde175"
BOUND = "dcbb35a096e34774f97b2dc78bea2dee3ce4cb0fe31f5df544b3c9e100c1fc82"
MODES = ("off", "on", "reverse", "toggle", "sameSign", "free")


def options(a, b, d):
    # Any pair of actions is constant inside a cell. Test breakpoints too, for ties.
    z = np.zeros_like(a)
    ends = np.sort(np.stack([z - 2, z + 2, z, -a, b]).clip(-2, 2), axis=0)
    points = np.concatenate(
        [z[None], d[None], -d[None], ends, (ends[1:] + ends[:-1]) / 2]
    )
    allowed = abs(points) < 2
    same = allowed & ((points == 0) | (np.sign(points) == np.sign(d)))
    take0 = points >= -a
    take1 = points <= b
    assert np.all(abs(d) < 2)
    return take0, take1, allowed, same


def solve(g, q, b, delta):
    depth, width = g.shape
    assert 2**depth == width and b.shape == delta.shape == (width - 2,)
    assert q.shape == (width,) and abs(q.sum() - 1) < 1e-12 and q.min() >= 0
    # Sum the terminal payoff over the last received bit. Each entry now belongs
    # to the prefix *before* that bit, as do all later continuation values.
    value = np.broadcast_to((g[-1] * q).reshape(2, -1).sum(0), (len(MODES), width // 2))
    for j in reversed(range(depth - 1)):
        k = 2**j
        sl = slice(2 * k - 2, 4 * k - 2)
        a, c = b[sl].reshape(2, k)
        d, e = delta[sl].reshape(2, k)
        assert np.array_equal(d, -e)
        take0, take1, allowed, same = options(a, c, d)
        now = (g[j] * q).reshape(-1, 2, k).sum(0)
        v0, v1 = np.split(value, 2, axis=1)
        both = np.where(take0, now[0], v0[:, None, :]) + np.where(
            take1, now[1], v1[:, None, :]
        )
        value = np.stack(
            [
                both[0, 0],
                both[1, 1],
                both[2, 2],
                both[3, :2].max(0),
                np.where(same, both[4], -np.inf).max(0),
                np.where(allowed, both[5], -np.inf).max(0),
            ]
        )
    out = value[:, 0]
    assert out[3] + 1e-12 >= max(out[:2]) and out[4] + 1e-12 >= out[3]
    assert out[5] + 1e-12 >= max(out)
    return out


def report():
    saved = data.PATH.with_name("rtm-autoresearch-1961-paired.json")
    bound = data.PATH.with_name("rtm-autoresearch-1938-stopping-range.json")
    assert data.sha(saved) == SCORE and data.sha(bound) == BOUND
    prev = json.loads(saved.read_text())
    assert prev["source"] == study.LOCK
    risk = prev["rows"]["mixture"]["brier"]
    top = json.loads(bound.read_text())["results"]["two"]["panels"]
    doc, base, p, choices, _ = study.load()
    x = model.policy.batch()[-1]
    b = model.policy.logits(x, torch.zeros_like(x[..., 1, 5])).numpy()
    assert np.array_equal(b >= 0, x[..., 1, 5].numpy() >= 0.01)
    with np.load(model.center.model.PATH, allow_pickle=False) as f:
        delta = model.adjust(f["scores"][[0, 5]])
    reverse = model.choose(x, -delta)
    np.testing.assert_array_equal(reverse[0], choices[6])
    y = study.trial.prior.prev.source.direct.load()[3].reshape(384, 64)
    q = study.trial.scenarios()[-1]
    rows = []
    for i, (rank, slot) in enumerate(doc["decisions"]):
        gains, flips = data.bound.suffix(base, p, i, y[i])
        g = np.stack([v[k, data.run.IDS] for v, k in zip(gains, slot[4:], strict=True)])
        w = q[flips]
        a = np.stack([solve(g, w, b[i], z[i]) for z in delta])
        for idx, col in enumerate((0, 5)):
            forced = np.stack([rank[0], choices[col, i], reverse[idx, i]])
            np.testing.assert_allclose(
                a[idx, :3], g[forced, data.run.IDS] @ w, rtol=0, atol=1e-12
            )
        rows.append(a)
    values = np.stack(rows) / 64
    np.testing.assert_array_equal(values[:, 0, -1], values[:, 1, -1])
    results = {}
    for j, k in enumerate(("paired_internal", "paired_mlp")):
        for m, name in enumerate(("adaptive", k)):
            assert abs(values[:, j, m].mean() - (risk["mixture"] - risk[name])) < 1e-12
        diff = values[:, j] - values[:, j, :1]
        panels = diff.reshape(3, 128, -1).mean(1)
        assert np.all(panels[:, -1] <= np.array(top) + 1e-12)
        results[k] = {
            name: {"gain": float(v.mean()), "panels": v.tolist()}
            for name, v in zip(MODES, panels.T, strict=True)
        }
    main = results["paired_internal"]
    return {
        "run": 1962,
        "source": study.LOCK,
        "score": SCORE,
        "upperReference": BOUND,
        "development": True,
        "newTargets": 0,
        "hindsight": True,
        "results": results,
        "predictionMet": min(main["free"]["panels"])
        >= 0.0005
        > min(main["sameSign"]["panels"]),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
