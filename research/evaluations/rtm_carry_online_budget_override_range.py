"""R4754. Minimum permitted change with perfect per-request hindsight."""

import json

import numpy as np
import rtm_carry_online_budget_recovery_gate_bound as bound
import torch

trial = bound.trial
prior = bound.prior
blend = bound.blend
REF = trial.train.ROOT / "rtm-autoresearch-4753-recovery-bound.json"
LOCK = "0ba575b664c06c9eb5ffa934784f44f4f6f49788efac4b2e8bdb54e762e6229f"
REGISTER = "f81c11c0a3bb6188f90029ac2ff4e995b8f6041d"
LIMIT = -1e-12


def required(r, d, e, mass, down, up):
    def gain(alpha):
        a = d * (e * (1 - alpha) if down else e)
        b = d * (e + (1 - e) * alpha if up else e)
        pred = np.clip(r, np.minimum(a, b), np.maximum(a, b))
        return float((mass * pred * (2 * r - pred)).sum())

    start = gain(0)
    end = gain(1)
    half = gain(0.5)
    quarter = gain(0.25)
    assert start <= quarter + 1e-15 and quarter <= half + 1e-15 and half <= end + 1e-15
    if start >= LIMIT:
        bracket = [0.0, 0.0]
    elif end < LIMIT:
        bracket = None
    else:
        lo, hi = 0.0, 1.0
        for _ in range(40):
            mid = (lo + hi) / 2
            if gain(mid) < LIMIT:
                lo = mid
            else:
                hi = mid
        assert gain(lo) < LIMIT <= gain(hi) and hi - lo < 1e-12
        bracket = [lo, hi]
    return {
        "bracket": bracket,
        "start": start,
        "end": end,
        "quarter": quarter,
        "half": half,
    }


def arrays(panel, i, t, table, cap, features, coeff):
    n, p, q, w, y, v, *_ = panel
    a = p[t]
    with np.load(blend.train.state.path(i + 5)) as z:
        u = z["steps"][:, 5] + 2
    ab, ba = prior.score.study.cross_predictions(i)[:, t]
    d, early, key = prior.fit.cells(a, q[t], ab, ba, u, v)
    loc = trial.src.index(features, n, t, u, v)
    when = np.arange(64)
    late = (v > u)[:, None, None] & (when >= v[:, None, None])
    age = (when - np.where(late, v[:, None, None], u[:, None, None])).clip(0)
    m = np.minimum(
        table[2 * (age + 64 * late) + (d > 0)], np.where(early, cap[key], 1.0)
    )
    x = coeff[loc, (d < 0).astype(int)]
    e = m * (1 + x[..., 0]) + (1 - m) * x[..., 1]
    assert e.min() >= -1e-15 and e.max() <= 1 + 1e-15
    return y[:, None] - a, d, e, np.broadcast_to(w[t, ..., None], a.shape)


def report():
    assert trial.src.sha(REF) == LOCK
    ref = json.loads(REF.read_text())
    base, (features, table, cap, old, _), _ = trial.inputs(True)
    _, coeff, _ = blend.coefficients(old)
    result = {}
    errors = []
    for i, (panel, meta) in enumerate(
        zip(prior.score.prior.panels(), prior.score.study.old.metadata(), strict=True)
    ):
        n = panel[0]
        assert n == meta[0]
        for t, name in enumerate(prior.score.factor.seal.SCHEDULES):
            r, d, e, w = arrays(panel, i, t, table, cap, features, coeff)
            for part, mask in meta[2].items():
                if part == "all":
                    continue
                for j, env in enumerate(("usual", "shifted")):
                    key = f"{n}/{env}/{name}/{part}"
                    keep = mask & (np.arange(256)[:, None] // 128 == j)
                    take = (d != 0) & (w > 0) & keep[:, None, :]
                    data = (r[take], d[take], e[take], w[take] / keep.sum())
                    row = {
                        k: required(*data, l, h)
                        for k, l, h in (
                            ("both", True, True),
                            ("reduce", True, False),
                            ("increase", False, True),
                        )
                    }
                    a = row["both"]
                    errors.extend(
                        [
                            abs(
                                a["start"]
                                - base["rows"][key][base["methods"].index("ensemble")]
                            ),
                            abs(
                                a["quarter"]
                                - ref["rows"][key][ref["methods"].index("allRequest")]
                            ),
                        ]
                    )
                    assert (
                        a["bracket"] is not None
                        and row["reduce"]["bracket"] is not None
                    )
                    for mode in ("reduce", "increase"):
                        b = row[mode]["bracket"]
                        assert b is None or b[1] >= a["bracket"][0]
                    result[key] = row
    assert len(result) == 60 and max(errors) < 2e-15
    return {
        "registration": REGISTER,
        "run": 4754,
        "source": LOCK,
        "rows": result,
        "maxError": max(errors),
        "limit": LIMIT,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
