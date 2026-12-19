"""R5293. Feasibility of a fixed probability mixture across all conditions."""

import json
from decimal import Decimal, localcontext

import numpy as np
import rtm_carry_online_budget_direct_anchor as previous
import torch

REG = "ac99ec8ce9b9e360fad6ddf7ded09ed0fe205fec"
SOURCE = previous.f.ROOT / "rtm-autoresearch-5292-direct-anchor.json"
LOCK = "30cb9b3a8ae71164a8968dfcbd1cfd05c70ae5a8de7702951702643a5670c99a"
EPS = 1e-14


class Collect:
    def __init__(self):
        self.rows = {}
        self.seen = set()

    def __call__(self, i, name, j, k, pred, y, one, w, masks, obs=None):
        token = (i, name, j, k)
        assert token not in self.seen
        self.seen.add(token)
        fixed = pred[:, 7:8]
        mid = previous.anchor.score(y[:, None], one, (fixed + pred) * 0.5)
        var = np.mean((pred - fixed) ** 2, axis=0)
        for e, env in enumerate(previous.risk.ENVS):
            sl = slice(128 * e, 128 * (e + 1))
            for m, values in enumerate((mid, var)):
                block = (values[:, sl] * w[sl, :, None]).sum(-2)
                for part, mask in masks.items():
                    key = f"{env}/{name}/{part}"
                    self.rows.setdefault(key, np.zeros((2, 2, 9)))[m, j] += (
                        block[:, mask[sl]].mean(-1) / 20
                    )

    def coefficients(self, means):
        assert len(self.seen) == 80 and self.rows.keys() == means.keys()
        coeff = {}
        worst = 0.0
        for key, (mid, var) in self.rows.items():
            end = np.array(means[key])
            start = np.broadcast_to(end[:, 7:8], end.shape)
            abc = np.stack((start, end - start + var, -var), axis=-1)
            for t, expect in [(0, start), (0.5, mid), (1, end)]:
                worst = max(worst, float(abs(abc @ [1, t, t * t] - expect).max()))
            coeff[key] = abc
        assert worst < 1e-12
        return coeff, worst


def feasible(rules):
    """Partition the unit interval at every real root, retain feasible cells and endpoints."""
    with localcontext() as context:
        context.prec = 60
        points = {Decimal(0), Decimal(1)}
        polys = []
        for name, (coef, strict) in rules.items():
            c, b, a = (Decimal.from_float(float(x)) for x in coef)
            polys.append((name, c, b, a, strict))
            if not a:
                roots = [-c / b] if b else []
            else:
                d = b * b - 4 * a * c
                roots = (
                    [] if d < 0 else [(-b + s * d.sqrt()) / (2 * a) for s in [-1, 1]]
                )
            points.update(x for x in roots if 0 <= x <= 1)
        pts = sorted(points)

        def fail(x):
            for name, c, b, a, strict in polys:
                v = c + x * (b + x * a)
                if v < Decimal("-1e-48") or (strict and v <= Decimal("1e-48")):
                    return name
            return None

        cells = []
        blockers = set()
        for k, l in enumerate(pts):
            for r in pts[k : k + 2]:
                why = fail((l + r) / 2)
                if why is None:
                    cells.append([float(l), float(r)])
                else:
                    blockers.add(why)
        return {
            "exists": bool(cells),
            "pointsOrOpenIntervals": cells,
            "blockers": sorted(blockers),
        }


def constraints(coeff, j):
    base = {}
    matched = {}
    best = {}
    for key, block in coeff.items():
        x = block[j]
        if not key.endswith("/all"):
            base[key] = (x[0] + [EPS, 0, 0], False)
            continue
        for m in [7, 6, 1, 2, 4, 3, 8]:
            target = base if m in (6, 7) else matched
            ref = [x[m].sum(), 0, 0] if m in (6, 7) else x[m]
            target[key + "/" + previous.NAMES[m]] = (x[0] - ref - [EPS, 0, 0], True)
        a, b, c = x[0]
        t = float(np.clip(-b / (2 * c), 0, 1)) if c < 0 else float(b > 0)
        best[key] = {
            "t": t,
            "gain": float(a + t * (b + t * c)),
            "half": float(a + 0.5 * (b + 0.5 * c)),
        }
    assert len(base) == 28 and len(matched) == 20
    return base, base | matched, best


def report():
    assert previous.f.pred.sha(SOURCE) == LOCK
    ref = json.loads(SOURCE.read_text())
    obs = Collect()
    replay = previous.report(obs)
    assert replay["predictions"] == ref["predictions"]
    err = max(
        float(abs(np.array(v) - ref["means"][key]).max())
        for key, v in replay["means"].items()
    )
    assert err < 1e-12
    coeff, worst = obs.coefficients(replay["means"])
    results = {}
    joint = {}
    shared = {}
    for j, name in enumerate(previous.ARMS):
        base, full, best = constraints(coeff, j)
        results[name] = {
            "protected": feasible({k: v for k, v in base.items() if not v[1]}),
            "base": feasible(base),
            "full": feasible(full),
            "perCondition": best,
        }
        for bucket, tests in [(shared, base), (joint, full)]:
            bucket.update({name + "/" + k: v for k, v in tests.items()})
    return {
        "run": 5293,
        "registration": REG,
        "source": LOCK,
        "exploratory": True,
        "replay": err,
        "identityError": worst,
        "coefficients": {k: v.tolist() for k, v in coeff.items()},
        "arms": previous.ARMS,
        "methods": previous.NAMES,
        "results": results,
        "jointBase": feasible(shared),
        "jointFull": feasible(joint),
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, allow_nan=False))
