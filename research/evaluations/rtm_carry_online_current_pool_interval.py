"""R2667–2670. Development-only feasibility of a global propagation adjustment."""

import json
import sys
from contextlib import redirect_stdout

import numpy as np
import rtm_carry_online_current_pool_calibrate_score as prev
import torch

score = prev.score
NAMES = ("internal", "direct", "linearized", "features")
GRID = np.arange(5) / 4
TOL = 1e-12


def intersect(intervals):
    if any(v is None for v in intervals):
        return None
    lo = max(v[0] for v in intervals)
    hi = min(v[1] for v in intervals)
    return [lo, hi] if lo <= hi else None


def profile(values):
    y = np.asarray(values, dtype=float)
    assert y.shape == (5,) and np.isfinite(y).all()
    a = float(2 * ((y[0] - y[2]) + (y[4] - y[2])))
    assert a >= -1e-14
    a = max(a, 0.0)
    b = float(y[4] - y[0] - a)
    c = float(y[0])

    def loss(t):
        return (a * t + b) * t + c

    err = float(abs(loss(GRID) - y).max())
    assert err < 1e-13
    best = float(np.clip(-b / (2 * a), 0, 1)) if a else float(b < 0)

    def feasible(tol):
        if loss(best) > tol:
            return None

        def end(edge):
            if loss(edge) <= tol:
                return edge
            good, bad = best, edge
            for _ in range(60):
                mid = (good + bad) / 2
                if loss(mid) <= tol:
                    good = mid
                else:
                    bad = mid
            return good

        return [end(0.0), end(1.0)]

    return {
        "grid": y.tolist(),
        "abc": [a, b, c],
        "error": err,
        "argmin": best,
        "min": loss(best),
        "exact": feasible(0.0),
        "relaxed": feasible(TOL),
    }


def summary(rows):
    return {s: intersect([r[s] for r in rows.values()]) for s in ("exact", "relaxed")}


def analyze(raw, ref):
    preds = [raw["full"], raw["none"]]
    for k in NAMES:
        preds.extend(prev.blend(raw["constant"], raw[k], t) for t in GRID)
    risk, masks = score.trial.review.previous.risks(np.stack(preds))
    f, none = risk[:2]
    result = {}
    for k, v in zip(NAMES, np.split(risk[2:], len(NAMES)), strict=True):
        np.testing.assert_allclose(
            v[0].mean(), ref["brier"]["constant"], rtol=0, atol=1e-13
        )
        rows = {}
        for name, baseline, phases in (
            ("full", f, score.TARGET),
            ("none", none, score.PROTECT),
        ):
            for phase in phases:
                mask = masks[phase]
                assert mask.dtype == bool and mask.any()
                diff = (v - baseline)[:, mask].mean(axis=1)
                if name == "none":
                    value = ref["protected"][phase]["mean"]
                else:
                    value = ref["full"][phase]
                np.testing.assert_allclose(diff[0], -value, rtol=0, atol=1e-13)
                rows[f"{name}/{phase}"] = profile(diff)
        assert len(rows) == 7
        result[k] = {"rows": rows, **summary(rows)}
    return result


def report(replay, lock):
    path = prev.fit.PATH.with_name("rtm-autoresearch-2666-calibrate.json")
    assert prev.fit.prev.data.model.sha(path) == lock
    doc = json.loads(path.read_text())
    assert doc["run"] == 2666 and doc["rates"]["internal"] == 0
    ctx, _, data = prev.prev.material(replay, prev.fit.HEADS)
    early = ctx[4]["internal"]
    by_stop = {}
    for name, stop in (("alarm", early), ("fourth", np.full_like(early, 3))):
        raw, _ = prev.prev.forecasts(replay, ctx, stop, data)
        ref = doc["profiles"][name]
        ref["full"] = {
            phase: doc["rows"][f"{name}/full/{phase}"]["mean"] for phase in score.TARGET
        }
        by_stop[name] = analyze(raw, ref)
    both = {k: summary({s: p[k] for s, p in by_stop.items()}) for k in NAMES}
    return {
        "run": 2670,
        "reference": lock,
        "tolerance": TOL,
        "profiles": by_stop,
        "both": both,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    with redirect_stdout(sys.stderr):
        out = report(score.trial.prior.replay(), sys.argv[1])
    print(json.dumps(out, sort_keys=True, indent=2, allow_nan=False))
