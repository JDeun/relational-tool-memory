"""R2260–2262. Verify on first alarm or at a preassigned deadline."""

import json
import sys
from contextlib import redirect_stdout

import numpy as np
import rtm_carry_online_current_opportunity as prior
import rtm_carry_online_current_prefix as prefix
import torch

review = prior.review
data = prior.data
LOCK = "10cf7c9c21369e71fe145ad1b1a32f8701828078186753093096c31087f62b8c"


def choose(first, deadline):
    if not 1 <= deadline <= 8:
        raise ValueError("deadline must be an ordinal in 1..8")
    return np.where((first >= 0) & (first < deadline - 1), first, deadline - 1)


def select(q, steps, first, deadline):
    j = choose(first, deadline)
    h, p = np.indices(first.shape)
    return q[j + 1, h, p], steps[h, j], j


def verify(base, q, possible, start, cut, errors):
    path = data.PATH.with_name("rtm-autoresearch-2259-opportunity.json")
    assert data.model.sha(path) == LOCK
    ref = json.loads(path.read_text())
    assert (
        ref["threshold"] == cut
        and len(errors) == ref["auditPaths"]
        and max(errors) < 1e-9
    )
    raw, masks = review.previous.risks(np.concatenate([q, base[None]]))
    for k in ("all", "returnedRule"):
        m = masks[k]
        for i, n in enumerate(prior.NAMES):
            r = ref["rows"][k][n]
            c = prior.coverage(possible[i], m.reshape(384, 64))
            assert all(c[key] == r[key] for key in c)
            assert abs((raw[-1] - raw[i])[m].mean() - r["gain"]) < 1e-14
    saved = prior.trial.decisions()
    steps, flips = saved["steps"], saved["flips"]
    doc = data.load(prior.scalar.LOCK)
    first = doc["test_choices"]
    np.testing.assert_array_equal(start, prior.schedule(steps, flips, first)[1])
    return steps, flips, first


def compare(delta, m, draws):
    item = review.paired.estimate(delta, draws, m)
    item["panelMeans"] = (item["panelSums"] / m.sum((1, 2))).tolist()
    return item


def gates(rows):
    a = rows["slot4"]["all"]
    b = rows["none"]["returnedRule"]
    return {
        "overall": a["mean"] > 0,
        "return": b["mean"] > 0,
        "panels": min(a["panelMeans"] + b["panelMeans"]) >= 0,
    }


def report(replay):
    base, q = replay[:2]
    steps, flips, first = verify(*replay)
    audit = {}
    forecasts = {}
    for d in (4, 6):
        p, t, j = select(q, steps, first, d)
        assert np.all((t >= 0) & (t < 64))
        early = j < d - 1
        np.testing.assert_array_equal(p[early], q[0][early])
        np.testing.assert_array_equal(p[~early], q[d][~early])
        visible = np.where(np.arange(64) >= t[..., None], j[..., None] + 1, 0)
        count, err = prefix.audit(np.stack([visible, p], axis=-1), steps, flips)
        assert count > 0 and err < 1e-10
        name = f"due{d}"
        forecasts[name] = p
        audit[name] = {
            "comparisons": count,
            "maxError": err,
            "earlyRate": float((early @ prior.scalar.WEIGHT).mean()),
            "historyEarly": int(early.any(-1).sum()),
        }
    forecasts.update(slot1=q[1], slot2=q[2], slot4=q[4], threshold=q[0], none=base)
    risk, masks = review.previous.risks(np.stack(list(forecasts.values())))
    draws = review.paired.draws()
    rows = {
        n: {
            k: compare(risk[i] - risk[0], masks[k], draws)
            for k in ("all", "returnedRule")
        }
        for i, n in enumerate(forecasts)
        if i
    }
    checks = gates(rows)
    return {
        "run": 2262,
        "source": LOCK,
        "audit": audit,
        "draws": len(draws),
        "brier": {
            n: {k: float(risk[i][masks[k]].mean()) for k in ("all", "returnedRule")}
            for i, n in enumerate(forecasts)
        },
        "gains": rows,
        "checks": checks,
        "advance": all(checks.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    with redirect_stdout(sys.stderr):
        result = report(prior.replay())
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
