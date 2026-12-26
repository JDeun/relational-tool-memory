"""R5150. Bound the largest common margin for a full product of action simplices."""

import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import rtm_carry_online_budget_gate_pairedfit as paired
import scipy
import torch
from scipy.optimize import linprog

basis = paired.basis
REG = "c9e581986a782011d1322ade0594af0c8f15e318"
SCALE = 1e6
LIMIT = 1e-11 * SCALE
METHODS = ("internal", "direct", "untied", "paired")


def project(x):
    z = x.reshape(-1, 5).clip(0)
    return (z / np.maximum(z.sum(1, keepdims=True), 1.0)).ravel()


def margin(b, c, target, x):
    v = x.reshape(b.shape[1], -1)
    grad = b - (c @ v[..., None]).squeeze(-1)
    return (grad * v).sum((1, 2)) - target


def tangent(b, c, target, x):
    v = x.reshape(b.shape[1], -1)
    g = (c @ v[..., None]).squeeze(-1)
    slope = b - 2 * g
    intercept = (v * g).sum((1, 2)) - target
    assert (
        np.max(abs((v * slope).sum((1, 2)) + intercept - margin(b, c, target, x)))
        < 1e-9
    )
    return slope.reshape(len(target), -1), intercept


def sparse(x):
    return [[int(i), float(x[i])] for i in np.flatnonzero(x)]


def verify(b, c, target, proof, correction):
    total = np.longdouble(0)
    gain = np.zeros(b.shape[1:], dtype=np.longdouble)
    b, c, target = [np.asarray(a, dtype=np.longdouble) for a in (b, c, target)]
    weight = np.longdouble(0)
    for rec in proof:
        idx, w = rec["row"], np.longdouble(rec["weight"])
        assert 0 <= idx < len(target) and w > 0
        x = np.zeros_like(gain)
        for i, value in rec["point"]:
            x.flat[i] = value
        assert x.min() >= 0 and x.reshape(-1, 5).sum(1).max() <= 1 + 1e-12
        d = (c[idx] @ x[..., None]).squeeze(-1)
        gain += w * (b[idx] - 2 * d)
        total += w * ((x * d).sum() - target[idx])
        weight += w
    assert abs(weight - 1) < 1e-10
    return float(
        (total + np.maximum(0, gain.reshape(-1, 5).max(1)).sum()) / weight + correction
    )


def solve(b, c, target, *, iterations=64):
    asymmetry = float(np.abs(c - c.swapaxes(-1, -2)).max())
    assert asymmetry < 1e-12
    c = (c + c.swapaxes(-1, -2)) * (0.5 * SCALE)
    b = b * SCALE
    target = target * SCALE
    n = int(np.prod(b.shape[1:]))
    assert n in (300, 540, 600, 1080)
    eig = float(np.linalg.eigvalsh(c).min())
    assert eig >= -1e-7
    # Any two points in each action simplex are at squared distance <=2.
    correction = (max(0.0, -eig) + 1e-10) * (2 * n // 5)
    cap = np.zeros((n // 5, n + 1))
    for j, r in enumerate(cap):
        r[5 * j : 5 * j + 5] = 1
    cuts = []

    def add(x, ix):
        slope, base = tangent(b, c, target, x)
        for i in ix:
            cuts.append((int(i), x, slope[i], base[i]))

    add(np.zeros(n), range(len(target)))
    start = np.zeros(n)
    start[4::5] = 1.0
    add(start, range(len(target)))
    best = -np.inf
    lower_x = None
    upper = np.inf
    trace = []
    best_proof = []
    mismatch = 0.0
    status = "unresolved"
    for j in range(iterations):
        slopes = np.array([a[2] for a in cuts])
        offsets = np.array([a[3] for a in cuts])
        matrix = np.vstack([np.column_stack((-slopes, np.ones(len(cuts)))), cap])
        rhs = np.r_[offsets, np.ones(len(cap))]
        opt = linprog(
            np.r_[np.zeros(n), -1],
            A_ub=matrix,
            b_ub=rhs,
            bounds=[(0, None)] * n + [(None, None)],
            method="highs-ds",
            options={
                "primal_feasibility_tolerance": 1e-8,
                "dual_feasibility_tolerance": 1e-8,
            },
        )
        if not opt.success:
            trace.append(["solver", int(opt.status), str(opt.message)])
            break
        w = np.maximum(0, -opt.ineqlin.marginals[: len(cuts)])
        assert abs(w.sum() - 1) < 1e-5
        w /= w.sum()
        ub = float(
            w @ offsets + np.maximum(0, (w @ slopes).reshape(-1, 5).max(1)).sum()
        )
        mismatch = max(mismatch, abs(ub + opt.fun))
        x = project(opt.x[:-1])
        scores = margin(b, c, target, x)
        if scores.min() > best:
            best = float(scores.min())
            lower_x = x.copy()
        if ub + correction < upper:
            upper = ub + correction
            best_proof = [
                {"row": cuts[i][0], "weight": float(w[i]), "point": sparse(cuts[i][1])}
                for i in np.flatnonzero(w)
            ]
        trace.append([len(cuts), best, upper])
        assert best <= upper + 1e-8
        if best > LIMIT:
            status = "feasible"
            break
        if upper < -LIMIT:
            status = "infeasible"
            break
        bad = np.argsort(scores, kind="stable")
        add(x, bad[: min(6, max(1, int((scores < 0).sum())))])
    if best_proof:
        check = verify(b, c, target, best_proof, correction)
        assert abs(check - upper) < 1e-8 and mismatch < 1e-5
        assert status != "infeasible" or check < -LIMIT
        assert status != "feasible" or margin(b, c, target, lower_x).min() > LIMIT
    return {
        "status": status,
        "upper": upper / SCALE if best_proof else None,
        "lower": best / SCALE if lower_x is not None else None,
        "proof": best_proof,
        "point": sparse(lower_x) if lower_x is not None else [],
        "traceMicro": trace,
        "eigenMin": eig / SCALE,
        "symmetry": asymmetry,
        "correction": correction / SCALE,
        "solverGap": mismatch / SCALE,
    }


def inputs(single, dual):
    files = []
    for name, lock in (
        ("5145-gate-basis", paired.joint.single.LOCK),
        ("5148-gate-combined", paired.LOCK),
        ("5146-gate-phasefit", paired.SINGLE),
    ):
        p = basis.t.path(name + ".json")
        assert basis.t.sha(p) == lock
        files.append(json.loads(p.read_text()))
    one, two, ref = files
    main = np.array([k.endswith("/all") for k in one["keys"]])
    for arm in basis.ARMS:
        rows = ref["results"][arm]["means"]
        target = np.maximum(rows["fixed"], rows["odds"]).reshape(3, 24)
        target = np.where(main, target + 1e-14, -1e-14)
        for mode in METHODS:
            if mode == "paired":
                pair = [
                    x.mean(1).numpy() for x in paired.load(dual, two, arm, "internal")
                ]
            else:
                pair = [
                    x.reshape(3, 4, *x.shape[1:]).mean(1).numpy()
                    for x in paired.joint.single.cached(single, one, arm, mode)
                ]
            for j, trial in enumerate(one["series"]):
                yield f"{arm}/{mode}/R{trial}", pair[0][j], pair[1][j], target[j]


def report(single, dual):
    results = {}
    for name, b, c, threshold in inputs(single, dual):
        r = solve(b, c, threshold)
        results[name] = r
        print(
            name,
            r["status"],
            len(r["traceMicro"]),
            r["upper"],
            file=sys.stderr,
            flush=True,
        )
    assert len(results) == 36
    return {
        "run": 5150,
        "registration": REG,
        "source": [paired.joint.single.LOCK, paired.LOCK, paired.SINGLE],
        "scipy": scipy.__version__,
        "results": results,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--single", type=Path)
    p.add_argument("--dual", type=Path)
    args = p.parse_args()
    if not __debug__:
        p.error("Assertions required")
    torch.set_num_threads(1)
    with TemporaryDirectory() as work:
        if args.single is None:
            args.single = Path(work) / "single"
            args.single.mkdir()
            basis.report(args.single)
        if args.dual is None:
            args.dual = Path(work) / "dual"
            args.dual.mkdir()
            paired.joint.report(args.dual)
        print(
            json.dumps(
                report(args.single, args.dual),
                sort_keys=True,
                allow_nan=False,
                indent=2,
            )
        )
