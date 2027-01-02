"""R5128. Upper bound for post-observation mixing with a per-group oracle."""

import json

import numpy as np
import rtm_carry_online_budget_gate_envelope as env

REG = "4854747390f55888e7615a432434094f72ee3ee0"
LOCK = "5e2e39e32f3f3a235b01db359b15a283323352db31e2e66cb41e20d087d492ab"
EPS = 1e-12


def pieces(i, record):
    src = env.gate.fit.data.path(i)
    assert env.gate.pred.sha(src) == record["hash"]
    with np.load(src) as z:
        index, key = z["group"].T
        use = z["common"][index, 2:4].astype(bool).any(1)
        b = z["b"][use][:, [3, 5]]
        c = z["c"][use][:, [3, 5]][:, :, [3, 5]]
        assert tuple(z["actions"][[3, 5]]) == ("outcome", "odds")
        assert len(np.unique(z["group"], axis=0)) == len(index)
    a = b[:, 0] - c[:, 0, 0]
    end = b[:, 1] - c[:, 1, 1]
    curve = c[:, 0, 0] + c[:, 1, 1] - c[:, 0, 1] - c[:, 1, 0]
    assert curve.min() > -1e-18
    slope = end - a + curve
    x = np.divide(slope, 2 * curve, out=np.zeros_like(a), where=curve > 0).clip(0, 1)
    best = np.maximum.reduce((a, end, a + x * (slope - x * curve)))
    grid = np.maximum(a, end)
    half = None
    for t in np.linspace(0, 1, 257):
        other = 1 - t
        direct = (
            other * b[:, 0]
            + t * b[:, 1]
            - (
                other**2 * c[:, 0, 0]
                + other * t * (c[:, 0, 1] + c[:, 1, 0])
                + t**2 * c[:, 1, 1]
            )
        )
        if t == 0.5:
            half = direct
        grid = np.maximum(grid, direct)
    assert np.min(best - grid) >= -1e-16
    assert np.max(best - grid - np.maximum(curve, 0) / (4 * 256**2)) < 1e-16
    return key[use] + 24 * (i // 4), np.column_stack(
        [a, half, end, best, grid, curve]
    ) / 4


def report():
    src = env.gate.fit.t.path("5125-gate-envelope.json")
    assert (
        env.gate.pred.sha(src) == LOCK
        and env.gate.pred.sha(env.gate.WEIGHTS) == env.gate.LOCK
    )
    ref = json.loads(src.read_text())
    data = json.loads(env.gate.WEIGHTS.read_text())
    assert data["keys"] == ref["keys"]
    parts = [pieces(i, v) for i, v in enumerate(data["checks"]["items"])]
    key = np.concatenate([r[0] for r in parts])
    values = np.concatenate([r[1] for r in parts])
    expected = np.array(ref["coefficients"]) @ np.array(
        [[1.0, 1.0, 1.0], [0.0, 0.5, 1.0], [0.0, -0.25, -1.0]]
    )
    results = {}
    peak = 0.0
    for i, k in enumerate(ref["keys"]):
        rows = values[key == i]
        total = rows.sum(0)
        peak = max(peak, float(abs(total[:3] - expected[i]).max()))
        best = rows[:, 3]
        forced = float(best.sum())
        gap = forced - float(total[4])
        bound = float(total[5]) / (4 * 256**2)
        assert -EPS <= gap <= bound + EPS
        retain = float(np.maximum(best, 0.0).sum())
        assert retain >= max(0.0, forced) - EPS and forced >= total[:3].max() - EPS
        saved = -np.sort(best[best < 0])
        curve = np.r_[forced, forced + np.cumsum(saved)]
        assert abs(curve[-1] - retain) < EPS
        stop = int(np.flatnonzero(curve >= -env.TOL)[0])
        if stop:
            assert curve[stop - 1] < -env.TOL
        assert curve[stop] >= -env.TOL
        results[k] = {
            "groups": len(rows),
            "forced": forced,
            "optional": retain,
            "loss": forced < -EPS,
            "gridGap": gap,
            "gridBound": bound,
            "required": stop,
            "previous": float(curve[stop - 1]) if stop else None,
            "at": float(curve[stop]),
        }
    assert peak < EPS
    return {
        "run": 5128,
        "registration": REG,
        "source": LOCK,
        "error": peak,
        "results": results,
        "impossible": [k for k, v in results.items() if v["loss"]],
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    print(json.dumps(report(), indent=2, sort_keys=True, allow_nan=False))
