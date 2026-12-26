"""R2306–2308. Defer the relation effect at the current slot if two readers disagree."""

import json
import sys
from contextlib import redirect_stdout

import numpy as np
import rtm_carry_online_current_alarm_family_score as family
import torch

old = family.old
trial, dev, prev = old.trial, old.dev, old.prev
PATHS = {**old.PATHS, **family.PATHS}
LOCKS = [
    "6a215776ffad3ef10ed36cde8ffef836d5d0ee8ad6f48c56ecb29d89f107ba5a",
    "83b1418ed79e15ae85d3677c80aa8a4a5ad5459387ecb6eb30974eb48bcb2b3f",
    "84585cd5a5e48b3032524358ecc260e2c9093bffa7da1cc441ebaaad14dfeeb6",
    "338997cd74782b5a3568c6698d4e11f4f2af6d97b9c22b862cce7f034614b1e6",
]
NAMES = old.study.NAMES
W = dev.W


def vote(first, second, default):
    assert first.shape == second.shape == default.shape
    assert all(np.isfinite(x).all() for x in (first, second, default))
    a, b, c = first >= 0, second >= 0, default >= 0
    fired = np.where(a == b, a, c)
    np.testing.assert_array_equal(fired, np.stack([a, b, c]).sum(0) >= 2)
    return np.where(fired, 1.0, -1.0)


def reach(choice):
    # The fourth review is compulsory and never evaluates another alarm.
    return choice[..., None] >= np.arange(3)


def counts(active):
    return np.einsum("hpo,p->o", active, W).tolist()


def screens(z, direct):
    internal, off, _, mixed = z
    stats = {}
    alarms = {}
    for key, primary in [("fallback", internal), ("directVote", direct)]:
        fired = vote(primary, mixed, off)
        j = old.decisions(fired)
        active = reach(j)
        tied = (primary >= 0) != (mixed >= 0)
        changed = (primary >= 0) != (fired >= 0)
        np.testing.assert_array_equal(
            (changed & active).any(-1), j != old.decisions(primary)
        )
        must_read = (mixed >= 0) != (off >= 0)
        # If the compact vote agrees with the default, the costly vote cannot matter.
        cheap = np.where(must_read, primary, mixed)
        np.testing.assert_array_equal(fired >= 0, cheap >= 0)
        stats[key] = {
            "reached": counts(active),
            "disagree": counts(active & tied),
            "overridden": counts(active & changed),
            "needed": counts(active & must_read),
        }
        alarms[key] = j
    return alarms, stats


def prepare(replay):
    assert old.model.sha(old.study.INPUT) == old.study.SOURCE
    x = old.inputs.export()["x"]
    with np.load(old.study.INPUT) as f:
        np.testing.assert_array_equal(x, f["x"])
    steps, flips, _ = trial.verify(*replay)
    fp, choices, _, other, _ = prev.forecasts(replay, old.prior.LOCK)
    _, logits = prev.fit.anchor.run.validate(old.prior.LOCK, **prev.fit.OPTIONS)
    raw = dict(zip(old.prior.NAMES, logits[..., :3], strict=True))
    for k, v in raw.items():
        np.testing.assert_array_equal(old.decisions(v), choices[k])
    review = trial.review
    y = review.previous.score.prior.prev.source.direct.load()[3].reshape(384, 1, 64)
    randomized = prev.matched.risk_of_randomized_stop(other, (replay[1][1:5] - y) ** 2)
    return x, steps, flips, fp, choices, raw, other, randomized, review.paired.draws()


def evaluate(replay, context, key, lock, rule=screens, candidate="fallback"):
    x, steps, flips, fp, choices, raw, other, randomized, draws = context
    z, _ = old.verified(PATHS[key], key, lock, x)
    np.testing.assert_array_equal(z[1] >= 0, raw["relationOff"] >= 0)
    if key == "0.8B":
        np.testing.assert_allclose(z[0], raw["internal"], atol=1e-8, rtol=0)
    alarms = dict(zip(NAMES, old.decisions(z), strict=True))
    extra, stats = rule(z, raw["direct"])
    assert candidate in extra and alarms.keys().isdisjoint(extra)
    f, j, audit = dev.select_all(replay[1], steps, flips, {**alarms, **extra})
    for k in ("direct", "mlp", "ordinal"):
        f[k], j[k] = fp[k], choices[k]
    for k, v in j.items():
        audit.setdefault(k, {})["reached"] = counts(reach(v))
    values, masks = trial.review.previous.risks(np.stack([*f.values(), replay[0]]))
    scores = dict(zip([*f, "none"], values, strict=True))
    scores["matchedDirect"] = randomized
    rows = {}
    ref = j[candidate]
    for k, r in scores.items():
        if k in (candidate, "none"):
            continue
        diff = r - scores[candidate]
        row = {phase: trial.compare(diff, masks[phase], draws) for phase in dev.PHASES}
        if k == "matchedDirect":
            change = 1 - np.take_along_axis(other, ref[..., None], axis=-1)[..., 0]
        else:
            change = ref != j[k]
            np.testing.assert_array_equal(f[candidate][~change], f[k][~change])
        row["changed"] = float((change @ W).mean())
        row["histories"] = int((change > 0).any(-1).sum())
        rows[k] = row
    protect = {
        k: trial.compare(scores["none"] - scores[candidate], masks[k], draws)
        for k in dev.PROTECTED
    }
    checks = prev.gates(rows, protect)
    checks["different"] = rows["internal"]["changed"] >= 0.01
    return {
        "lock": lock,
        "audit": audit,
        "activity": stats,
        "brier": {k: float(v.mean()) for k, v in scores.items()},
        "gains": rows,
        "protected": protect,
        "checks": checks,
        "pass": all(checks.values()),
    }


def report(replay):
    ctx = prepare(replay)
    results = {
        k: evaluate(replay, ctx, k, lock) for k, lock in zip(PATHS, LOCKS, strict=True)
    }
    return {
        "run": 2308,
        "input": old.study.SOURCE,
        "weights": old.study.LOCK,
        "direct": old.prior.LOCK,
        "draws": len(ctx[-1]),
        "profiles": results,
        "pass": all(v["pass"] for v in results.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    with redirect_stdout(sys.stderr):
        result = report(trial.prior.replay())
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
