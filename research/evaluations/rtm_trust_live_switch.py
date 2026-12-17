"""R1340–41. Bound the gain from changing which internal signals are trusted."""

import json

import numpy as np
import rtm_trust_live_corners_limit as prior
import torch

study, b = prior.study, prior.b
root = study.t.root


def costs(loss):
    n, t, k = loss.shape
    assert n > 0 and t > 0 and k > 0 and np.isfinite(loss).all()
    # Each column is an upper limit on transitions, not an exact count.
    value = np.repeat(loss[:, 0:1], t, axis=1)
    for i in range(1, t):
        value[:, 1:] = np.minimum(value[:, 1:], value[:, :-1].min(-1, keepdims=True))
        value += loss[:, i : i + 1]
    out = value.min(-1) / t
    np.testing.assert_allclose(out[:, 0], loss.mean(1).min(-1), atol=1e-12, rtol=0)
    np.testing.assert_allclose(out[:, -1], loss.min(-1).mean(1), atol=1e-12, rtol=0)
    assert (np.diff(out, axis=1) <= 1e-12).all()
    return out


def hull(cost):
    ids = []
    for i in range(len(cost)):
        while len(ids) > 1:
            a, c = ids[-2:]
            if (cost[c] - cost[a]) * (i - c) < (cost[i] - cost[c]) * (c - a):
                break
            ids.pop()
        ids.append(i)
    q = np.interp(np.arange(len(cost)), ids, cost[ids])
    assert (q <= cost + 1e-12).all() and (np.diff(q, 2) >= -1e-12).all()
    return q


def panel(x, y, ref, free):
    x = x.reshape(-1, 64, 4)
    y = y.reshape(-1, 64, 1)
    loss = (x - y) ** 2
    hard = costs(loss)
    relaxed = np.stack([hull(v) for v in hard])
    penalty = (np.ptp(x, axis=2) ** 2).mean(1) / 4
    soft = np.maximum(relaxed - penalty[:, None], hard[:, -1:])
    assert np.all(soft <= hard + 1e-12)
    np.testing.assert_allclose(soft[:, -1], hard[:, -1], atol=1e-12, rtol=0)
    for z in (hard, soft):
        assert abs(z[:, -1].mean() - free) < 1e-12

    def dump(cost):
        upper = ref - cost.mean(0) + 1e-12
        feasible = np.flatnonzero(upper >= 0.0005)
        return {
            "vsBestUpper": upper.tolist(),
            "atEight": float(upper[8]),
            "firstNotExcluded": int(feasible[0]) if len(feasible) else None,
        }

    return {
        "hard": dump(hard),
        "soft": dump(soft),
        "penalty": penalty.tolist(),
        "perHistory": hard.tolist(),
        "convex": relaxed.tolist(),
    }


def report():
    doc = b.fresh.read(study.PATH)
    assert study.digest(doc) == prior.LOCK
    bound = json.loads((root / "rtm-autoresearch-1339-limit.json").read_bytes())
    scores = json.loads((root / "rtm-autoresearch-1337-stages.json").read_bytes())
    assert bound["predictions"] == prior.LOCK and scores["internal"] == doc["source"]
    inputs = study.t.s.score.controls()
    panels = {}
    for k, sl in (("pairs", slice(0, 8192)), ("mixed", slice(8192, None))):
        _, y, _ = inputs[k]
        base = bound["panels"][k]
        rows = {}
        for m, data in doc["models"].items():
            x = np.asarray(data["corners"])[sl]
            check = scores["models"][m]["summary"]["tool"][k]["brier"]
            assert check[base["best"]] == base["brier"]
            for i, key in enumerate(study.KEYS):
                assert (
                    abs(
                        ((x[:, i] - y.ravel()) ** 2).mean()
                        - check["age_both" if key == "off" else key]
                    )
                    < 1e-12
                )
            free = base["models"][m]["free"]["loss"]
            rows[m] = panel(x, y, base["brier"], free)
        panels[k] = {"best": base["best"], "brier": base["brier"], "models": rows}
    return {
        "run": [1340, 1341],
        "eligible": False,
        "newTargets": 0,
        "heldTargets": 12288,
        "source": prior.LOCK,
        "panels": panels,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report())
