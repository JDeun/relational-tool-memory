"""R4339-4344, R4353-4364. Exact constant-pair certificates on recorded trials."""

import argparse
import json
from collections import Counter
from fractions import Fraction as Q

import numpy as np
import rtm_carry_online_budget_posterior_pair as train
import torch

dual = train.dual
score = train.untied.study.score
REGISTER = "b396c8270b39249e4b7dfcaeacbb327fcd016ef8"


def evaluate(poly, u, v):
    return sum(p * u**i * v**j for (i, j), p in np.ndenumerate(poly))


def quadratic_max(a, b, c):
    candidates = [c, a + b + c]
    if a < 0 and 0 < -b / (2 * a) < 1:
        candidates.append(c - b * b / (4 * a))
    return max(candidates)


def maxima(poly):
    # With the other factor fixed, the loss is a convex quadratic.
    return [quadratic_max(*(p[1] + 2 * p[2])[::-1]) for p in (poly, poly.T)]


def certify(poly):
    bound = evaluate(poly, 1, 1)
    diff = poly.copy()
    diff[0, 0] -= bound
    slopes = maxima(poly)
    if max(slopes) < 0:
        return "strict", None, 0
    for axis, p in enumerate((poly, poly.T)):
        _, linear, quad = p.sum(1)
        assert quad >= 0
        slope = linear + 2 * quad
        if slope > 0:
            opt = max(Q(0), -linear / (2 * quad)) if quad else Q(0)
            pair = (opt, Q(1)) if axis == 0 else (Q(1), opt)
            assert evaluate(diff, *pair) < 0
            return "counterexample", pair, 0
    if max(slopes) <= 0:
        return "monotone", None, 0
    boxes = [(Q(0), Q(1), Q(0), Q(1), 0)]
    to_basis = np.array([[1, 0, 0], [Q(-1, 2), 2, Q(-1, 2)], [0, 0, 1]], dtype=object)
    unresolved = False
    steps = 0
    while boxes and steps < 4096:
        a, b, c, d, depth = boxes.pop()
        steps += 1
        x = [a, (a + b) / 2, b]
        y = [c, (c + d) / 2, d]
        values = np.array([[evaluate(diff, u, v) for v in y] for u in x], dtype=object)
        for i, j in np.ndindex(3, 3):
            if values[i, j] < 0:
                return "counterexample", (x[i], y[j]), steps
        coeff = to_basis @ values @ to_basis.T
        if coeff.min() >= 0:
            continue
        if depth == 12:
            unresolved = True
        else:
            boxes.extend(
                (x[i], x[i + 1], y[j], y[j + 1], depth + 1) for i, j in np.ndindex(2, 2)
            )
    return ("unknown" if unresolved or boxes else "bernstein"), None, steps


def exact(a, q, ab, ba, w, y, mask):
    # Map each float to a common integer scale before subtracting or multiplying.
    assert np.isin(y, [0, 1]).all() and w.min() >= 0 and mask.any()
    h, j, k = np.where(
        mask[:, None, :] & (w[..., None] > 0) & ((a != q) | (a != ab) | (a != ba))
    )
    cols = [x[h, j, k] for x in (a, q, ab, ba)] + [w[h, j]]
    table = {
        float(v): float(v).as_integer_ratio() for v in np.unique(np.concatenate(cols))
    }
    unit = max((d for _, d in table.values()), default=1)
    nums = {v: n * (unit // d) for v, (n, d) in table.items()}
    powers = [0] * 9
    full = 0
    fixed = 0
    for row in zip(*cols, y[h, k], strict=True):
        first, second, inside, outside, weight = (nums[v] for v in row[:-1])
        e = int(row[-1]) * unit - first
        x = outside - first
        t = inside - first
        f = second - outside - inside + first
        powers[3] -= 2 * weight * e * x
        powers[1] -= 2 * weight * e * t
        powers[4] += 2 * weight * (x * t - e * f)
        powers[6] += weight * x * x
        powers[2] += weight * t * t
        powers[7] += 2 * weight * x * f
        powers[5] += 2 * weight * t * f
        powers[8] += weight * f * f
        full += weight * ((e + first - second) ** 2 - e * e)
        fixed += weight * ((5 * (e + first) - inside - 4 * second) ** 2 - 25 * e * e)
    den = unit**3
    poly = np.array([Q(v, den) for v in powers], object).reshape(3, 3)
    assert evaluate(poly, 1, 1) == Q(full, den)
    assert evaluate(poly, Q(4, 5), 1) == Q(fixed, 25 * den)
    return poly, len(h), int(mask.sum())


def describe(raw):
    p, active, n = raw
    verdict, pair, boxes = certify(p)
    if not active:
        assert not p.any()
        verdict = "noExposure"
    end = evaluate(p, 1, 1)
    fixed = evaluate(p, Q(4, 5), 1)
    witness = None
    if pair:
        delta = evaluate(p, *pair) - end
        assert delta < 0 and all(0 <= v <= 1 for v in pair)
        witness = {
            "pair": list(map(str, pair)),
            "gain": float(-delta / n),
            "exact": str(-delta / n),
        }
    return {
        "requests": n,
        "paths": active,
        "verdict": verdict,
        "witness": witness,
        "boxes": boxes,
        "coefficients": [str(v) for v in p.ravel()],
        "maxDerivatives": [str(v / n) for v in maxima(p)],
        "fullGain": float(-end / n),
        "fixedGain": float(-fixed / n),
    }


def combine(rows):
    p, a, n = zip(*rows, strict=True)
    return sum(p), sum(a), sum(n)


def training():
    data, _ = dual.fit.inputs()
    rows = []
    for i in range(5):
        u = data["arrival"][i]
        with np.load(dual.base.calibration.past.output(i)) as f:
            assert int(f["trial"]) == dual.base.calibration.past.RUNS[i]
            both = np.where(
                np.arange(64) >= u[None, None, :, None, None], f["cross"], 0.0
            )
        mask = np.ones_like(data["targets"][i], bool)
        rows.append(
            combine(
                [
                    exact(
                        data["first"][i, t],
                        data["second"][i, t],
                        both[0, t],
                        both[1, t],
                        data["weight"][i, t, 0],
                        data["targets"][i],
                        mask,
                    )
                    for t in range(2)
                ]
            )
        )
    result = {"all": describe(combine(rows))}
    for i, n in enumerate(dual.base.calibration.past.RUNS):
        result[f"only/{n}"] = describe(rows[i])
        result[f"without/{n}"] = describe(combine(rows[:i] + rows[i + 1 :]))
    grid = train.material()[1]["grid"]
    assert grid["pair"] == [1.0, 1.0]
    for key, name in (("minimum", "fullGain"), ("fixed", "fixedGain")):
        assert abs(grid[key] + result["all"][name] * result["all"]["requests"]) < 1e-11
    return result


def report():
    fit = training()
    dev = {}
    ref = json.loads((train.ROOT / "rtm-autoresearch-4264-retreat.json").read_text())
    assert ref["methods"][5] == "relationOff"
    for i, (panel, meta) in enumerate(
        zip(score.prior.panels(), score.study.old.metadata(), strict=True)
    ):
        n, p, q, w, y, *_ = panel
        assert n == meta[0] == score.factor.RUNS[i]
        ab, ba = score.study.cross_predictions(i)
        for t, s in enumerate(score.factor.seal.SCHEDULES):
            for j, env in enumerate(("usual", "shifted")):
                sl = slice(j * 128, (j + 1) * 128)
                for part, mask in meta[2].items():
                    key = f"{env}/{s}/{part}"
                    item = describe(
                        exact(
                            p[t, sl],
                            q[t, sl],
                            ab[t, sl],
                            ba[t, sl],
                            w[t, sl],
                            y[sl],
                            mask[sl],
                        )
                    )
                    assert abs(item["fixedGain"] - ref["rows"][f"{n}/{key}"][5]) < 2e-15
                    dev[f"{n}/{key}"] = item
    assert len(dev) == 72 and len(fit) == 11
    return {
        "run": 4364,
        "registration": REGISTER,
        "training": fit,
        "development": dev,
        "summary": {
            flag: dict(
                Counter(
                    v["verdict"] for k, v in dev.items() if k.endswith("/all") == full
                )
            )
            for flag, full in (("overall", True), ("protected", False))
        },
    }


def check():
    assert quadratic_max(Q(-4), Q(4), Q(2)) == 3

    def test(items):
        p = np.full((3, 3), Q(0), object)
        for i, j, c in items:
            p[i, j] = Q(c)
        return certify(p)

    assert test([(1, 0, -3), (0, 1, -3), (2, 0, 1), (0, 2, 1)])[0] == "strict"
    assert test([(2, 0, 1), (1, 0, -1)])[1] == (Q(1, 2), Q(1))
    # (1-u)^2 + (1-v)^2 plus a nonnegative interaction.
    assert test(
        [
            (2, 0, 1),
            (1, 0, -2),
            (0, 2, 1),
            (0, 1, -2),
            (1, 1, 1),
            (1, 2, -1),
            (2, 1, -1),
            (2, 2, 1),
        ]
    )[0] in ("monotone", "bernstein")
    # A valley along u=v where (1,1) is optimal, yet coordinatewise monotonicity fails.
    assert test([(2, 0, 1), (0, 2, 1), (1, 1, -2)])[0] == "unknown"


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    torch.set_num_threads(1)
    if p.parse_args().check:
        check()
        print("exact fixtures passed")
    else:
        print(json.dumps(report(), indent=2, sort_keys=True, allow_nan=False))
