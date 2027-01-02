"""R833. Is the first provenance mismatch enough to prioritize the second check?"""

import json
from itertools import product

import numpy as np
import rtm_pair_half_budget as half

audit, study, ROOT = half.audit, half.study, half.ROOT
CHOICES = np.array(list(product((0, 1), repeat=8)))
SLOT = np.arange(8)


def conditional(raw, flags):
    p, _, w = half.fit.utility.internal.decode(raw)
    posterior = []
    for axis in range(2):
        first = flags[..., axis].astype(int) * (1 << axis)
        both = first + (1 << (1 - axis))
        a, c = [np.take_along_axis(w, i[..., None], -1)[..., 0] for i in (first, both)]
        u, v = [np.take_along_axis(p, i[..., None], -1)[..., 0] for i in (first, both)]
        var = (a / (a + c)) * (c / (a + c))
        posterior.append(((a * u + c * v) / (a + c), var, var * (u - v) ** 2))
    pred, unc, value = [np.stack(x, -1) for x in zip(*posterior, strict=True)]
    return pred, {
        "uniform": np.zeros_like(value),
        "mismatch": (~flags).astype(float),
        "uncertainty": unc,
        "value": value,
    }


def top_four(x):
    boundary = np.sort(x, -1)[..., 4, None]
    tie = np.isclose(x, boundary, rtol=0, atol=1e-12)
    above = (x > boundary) & ~tie
    result = above + tie * ((4 - above.sum(-1, keepdims=True)) / tie.sum(-1, keepdims=True))
    np.testing.assert_allclose(result.sum(-1), 4)
    return result


def expected(first, scores, loss, full):
    probability = first[SLOT, CHOICES].prod(-1)
    keep = probability > 0
    outcomes, prob = CHOICES[keep], probability[keep]
    assert abs(prob.sum() - 1) < 1e-12
    before = loss[SLOT, outcomes]
    result = {}
    for k, v in scores.items():
        weight = top_four(v[SLOT, outcomes])[:, :, None]
        result[k] = (prob[:, None, None] * (before + weight * (full - before))).sum(0)
    return result


def evaluate(v, extra=None):
    s = study.b.fresh.read(ROOT / f"rtm-autoresearch-{v}-probe-evidence.json.gz")
    ref = json.loads((ROOT / f"rtm-autoresearch-{v}-forecast-commitment.json").read_bytes())
    assert ref["commitment"] == s["seal"] == study.digest(s["sealed"])
    with audit.rep.activate(v):
        y = study.run.outcomes(s)[:, None, :8]
    data = s["sealed"]
    x = np.asarray([r[1] for r in data["rows"]]).reshape(2, 32, 4, 16)[0]
    pred, scores = conditional(x, np.asarray(data["flags"], bool))
    if extra:
        assert scores.keys().isdisjoint(extra)
        scores.update(extra)
    checks = np.array(data["predictions"]["checked"])
    np.testing.assert_allclose(pred, checks[:, :, 0], atol=1e-12, rtol=0)
    first = np.asarray(data["actions"]["qwen-2b"]["value"])
    loss = (checks - y[..., None]) ** 2
    full = (np.asarray(data["predictions"]["both"]) - y) ** 2
    result = {k: np.full_like(full, np.nan) for k in scores}
    schedule = half.schedules()[v]
    for block in range(4):
        for cfg in schedule[block]:
            idx = SLOT + 8 * block, cfg
            row = expected(first[idx], {k: a[idx] for k, a in scores.items()}, loss[idx].transpose(0, 2, 1), full[idx])
            for k, a in row.items():
                result[k][idx] = a
    result["first"] = study.check.mix(loss, first)
    result["both"] = full
    assert all(np.isfinite(a).all() for a in result.values())
    np.testing.assert_allclose(result["uniform"], (result["first"] + full) / 2)
    return result, np.array(data["data"]["novel"], bool), int(np.sum(first[..., 0] == 0.5))


def summary(rows):
    table = {}
    for k in rows[0][0]:
        loss = np.stack([r[k] for r, n, t in rows])
        blocks = np.stack([r["uniform"] - r[k] for r, n, t in rows]).reshape(4, 4, 8, -1).mean((2, 3))
        table[k] = {
            "brier": float(loss.mean()),
            "novel": float(np.mean([r[k][n].mean() for r, n, t in rows])),
            "gainVsUniform": float(blocks.mean()),
            "bounds": audit.bootstrap(blocks),
            "byFamily": blocks.mean(1).tolist(),
        }
    primary = table["mismatch"]
    passed = (
        all(table[k]["brier"] - primary["brier"] >= 0.0005 for k in ("uniform", "uncertainty", "value"))
        and primary["bounds"][0] > 0
        and primary["novel"] <= table["uniform"]["novel"]
    )
    return {"run": 833, "firstTies": [t for _, _, t in rows], "newTargets": 0, "scores": table, "advance": passed}


if __name__ == "__main__":
    study.b.decoder.print_report(summary([evaluate(v) for v in audit.rep.families]))
