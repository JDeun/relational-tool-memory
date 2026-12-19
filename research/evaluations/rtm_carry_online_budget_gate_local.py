"""R5126. Replay the waiting blend and attribute apparent local advantages."""

import json
import sys
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_gate_envelope as env

REG = "2c79c126b27096679b1994059257741635791bbb"
LOCK = "5e2e39e32f3f3a235b01db359b15a283323352db31e2e66cb41e20d087d492ab"
t = env.gate.fit.t
s = env.gate.fit.data.s
X = np.array([0.0, 0.5, 1.0])
TOL = env.TOL


def panel(doc, y, masks, reply, keys):
    out = np.zeros((3, 4, 24))
    steps = doc["steps"]
    for sched, name in enumerate(s.old.forecast.SCHEDULES):
        w = doc["prob"][sched]
        for k in range(64):
            h, f = np.where((w > 0) & ((steps[:, 5] + 2 <= k)[:, None]))
            if not len(h):
                continue
            due = steps[h, 5] + 2
            late = steps[h, 6]
            fresh = (late > due) & (late <= k)
            seen = ((steps[h] > due[:, None]) & (steps[h] <= k)).any(1)
            stage = np.where(fresh, 2, seen.astype(int))
            at = np.where(fresh, late, due)
            assert (at <= k).all()
            a, b, ab = [doc[z][sched, h, f, k] for z in ("one", "two", "ab")]
            p = reply[sched, h, f, at]
            prob = np.where((doc["flips"][h, f] & 32) > 0, p, 1 - p)
            assert (prob > 0).all() and (prob < 1).all()
            weak = a + np.minimum(1, (1 - prob) / prob) * (0.8 * b + 0.2 * ab - a)
            predictions = np.column_stack(
                [a, *[np.where(stage > 0, (1 - x) * ab + x * weak, a) for x in X]]
            )
            actual = y[h, k]
            effect = w[h, f, None] * (
                (a - actual)[:, None] ** 2 - (predictions - actual[:, None]) ** 2
            )
            for j, kind in enumerate(s.old.ENVS):
                for part, mask in masks.items():
                    index = keys.index(f"{kind}/{name}/{part}")
                    keep = (h // 128 == j) & mask[h, k]
                    np.add.at(
                        out[:, :, index],
                        stage[keep],
                        effect[keep] / mask[128 * j : 128 * (j + 1)].sum(),
                    )
    assert not out[0].any() and not out[:, 0].any()
    return out


def replay(keys):
    records = []

    def collect(i, doc, y, masks, check, folder, held=False):
        n = i + 4 * int(held)
        assert n == len(records)
        reply, _ = (s.transfer.trial.forecast if held else s.old).inputs(i, doc)
        records.append(panel(doc, y, masks, reply, keys))
        print(n, file=sys.stderr, flush=True)

    with patch.object(s.origin, "collect", collect):
        s.origin.build(t.ROOT)
    docs, labels = s.transfer.archive()
    for i, (doc, (y, masks)) in enumerate(zip(docs, labels, strict=True)):
        collect(i, doc, y, masks, s.transfer.duration.check(i, t.ROOT), t.ROOT, True)
    return np.stack(records)


def report():
    src = t.path("5125-gate-envelope.json")
    assert t.sha(src) == LOCK and t.sha(env.gate.WEIGHTS) == env.gate.LOCK
    d = json.loads(src.read_text())
    trained = json.loads(env.gate.WEIGHTS.read_text())
    keys = d["keys"]
    assert keys == trained["keys"]
    panels = replay([k.split("/", 1)[1] for k in keys[:24]])
    actual = (
        panels.sum(1).reshape(2, 4, 4, 24).mean(1).transpose(1, 0, 2).reshape(4, 48)
    )
    coeff = np.array(d["coefficients"])
    expected = coeff @ np.stack((np.ones(3), X, -(X**2)))
    peak = float(abs(actual[1:].T - expected).max())
    assert peak < 1e-12
    a, b, c = coeff.T
    vertex = np.where(
        c > 0, np.divide(b, 2 * c, out=np.zeros_like(b), where=c > 0), b > 0
    ).clip(0, 1)
    best = a + b * vertex - c * vertex**2
    assert np.min(best - expected.max(1)) >= -TOL
    results = {}
    common = np.ones(len(keys), bool)
    for arm, methods in trained["scores"].items():
        scores = {k: np.array(v["means"]) for k, v in methods.items()}
        internal = scores["internal"]
        local = internal > best + TOL
        core = np.maximum.reduce([scores[k] for k in ("off", "relationOff", "direct")])
        all_other = np.maximum.reduce([v for k, v in scores.items() if k != "internal"])
        wins = local & (internal > all_other + TOL)
        common &= wins
        results[arm] = {
            "above": [k for k, m in zip(keys, local, strict=True) if m],
            "core": [
                k
                for k, m in zip(keys, local & (internal > core + TOL), strict=True)
                if m
            ],
            "all": [k for k, m in zip(keys, wins, strict=True) if m],
            "margins": {k: (v - best).tolist() for k, v in scores.items()},
        }
    return {
        "registration": REG,
        "run": 5126,
        "source": LOCK,
        "keys": keys,
        "error": peak,
        "panels": panels.tolist(),
        "half": actual[2].tolist(),
        "vertex": vertex.tolist(),
        "best": best.tolist(),
        "results": results,
        "common": [k for k, m in zip(keys, common, strict=True) if m],
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    print(json.dumps(report(), indent=2, sort_keys=True, allow_nan=False))
