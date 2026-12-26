"""Fit and verify twelve Dory maps using only the sealed training features."""

import argparse
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
from rtm_repair_memodaydory_budget import META
from rtm_repair_memodaydory_budgetcert import certificate
from rtm_repair_memodaydory_budgetfit import solve
from rtm_repair_memodaydory_margincheck import check
from rtm_repair_memodaydory_marginfit import fit
from rtm_repair_memodaydory_mistake_prepare import TRAIN, targets

REG = "f154c418f8c18a7ec60c15b5c8c1c90873769255"
SOURCE = io.ROOT / "rtm-dory2-cpu-mistake-db514a2a1" / "train.json"


def _setup(raw, y):
    x, z, jac, base, norm = (
        np.asarray(raw[key], dtype=np.float64)
        for key in ("x", "z", "pre", "base", "norm")
    )
    labels = np.asarray(y, dtype=np.float64)
    if (
        jac.ndim != 2
        or jac.shape[0] != 64
        or jac.shape[1] < 4
        or x.shape != (64, 2 * jac.shape[1] + 1)
        or z.shape != x.shape
        or labels.shape != (64,)
        or base.shape != (64,)
        or norm.shape != (64,)
        or not np.isin(labels, [0, 1]).all()
        or not all(np.isfinite(a).all() for a in (x, z, jac, base, norm))
        or (norm <= 0).any()
        or (x[:, -1] != 1).any()
        or (z[:, -1] != 1).any()
    ):
        raise ValueError(
            "Expected 64 finite training rows, positive norms and binary labels"
        )

    eig, vec = np.linalg.eigh(jac @ jac.T)
    if eig[-4] <= np.finfo(float).eps * eig[-1]:
        raise ValueError("Insufficient rank for four writer directions")
    basis = (vec[:, -4:].T @ jac) / np.sqrt(eig[-4:, None])
    np.testing.assert_allclose(basis @ basis.T, np.eye(4), atol=1e-9, rtol=0)
    sigma = np.sqrt(eig[-4:].sum() / len(jac))
    radius = 0.05 * sigma * norm
    sign = 2 * labels - 1
    target = 2 - sign * base
    directions = jac @ basis.T / sigma
    paths = []
    for index, f in enumerate((x, z, x, x, z, x), 1):
        if index > 3:
            f = np.column_stack((f[:, : jac.shape[1]], f[:, -1]))
        internal = index % 3 == 0
        grad = jac if internal else None
        a = sign[:, None] * (directions if internal else 1.0)
        args = (f, base, labels, grad)
        paths.append((args, a, basis if internal else np.eye(1)))
    return sigma, radius, target, paths


def produce(raw, y):
    """Return the exact FP32 bundle consumed by the physical reader."""
    sigma, radius, target, paths = _setup(raw, y)
    values = {"sigma": np.array([sigma], dtype=np.float32)}
    for i, (args, a, basis) in enumerate(paths, 1):
        values[f"w{i}"], values[f"v{i}"] = fit(*args, loss="margin")
        features = args[0]
        coef, _, _ = solve(features @ features.T, a, target, radius)
        # The optimizer writes in normalized coordinates. The model expects
        # the original hidden-state displacement, unlike scalar direct scores.
        w = features.T @ coef
        if i % 3 == 0:
            w /= sigma
        values[f"w{i + 6}"] = w.astype(np.float32)
        values[f"v{i + 6}"] = basis.astype(np.float32)
    return values


def _rounding(stored, exact):
    np.testing.assert_array_equal(stored, exact.astype(np.float32), strict=True)
    return float(np.max(abs(stored.astype(np.float64) - exact)))


def audit(raw, y, values):
    """Validate unbounded stationarity and re-solve every constrained problem."""
    expected = {"sigma"} | {f"{tag}{i}" for tag in ("w", "v") for i in range(1, 13)}
    if set(values) != expected or any(
        v.dtype != np.float32 or not np.isfinite(v).all() for v in values.values()
    ):
        raise ValueError(
            "Expected exactly twelve finite FP32 maps and one shared scale"
        )
    sigma, radius, target, paths = _setup(raw, y)
    singular = np.linalg.svd(raw["pre"].astype(np.float64), compute_uv=False)
    np.testing.assert_allclose(
        sigma, np.linalg.norm(singular[:4]) / 8, atol=0, rtol=1e-10
    )
    _rounding(values["sigma"], np.array([sigma]))
    if values["sigma"][0] <= 0:
        raise ValueError("Invalid FP32 scale")
    reports = {}
    for i, (args, a, basis) in enumerate(paths, 1):
        reports[str(i)] = check(*args, values[f"w{i}"], values[f"v{i}"], "margin")
        f = args[0]
        coef, normal, steps = solve(f @ f.T, a, target, radius)
        proof = certificate(f, a, target, radius, coef, normal)
        j = i + 6
        units = sigma if args[3] is not None else 1.0
        w = f.T @ coef / units
        reports[str(j)] = {
            "verified": True,
            "iterations": int(steps),
            **proof,
            "maxWeightRounding": _rounding(values[f"w{j}"], w),
            "maxBasisRounding": _rounding(values[f"v{j}"], basis),
        }
    return {
        "verified": True,
        "sigma": float(values["sigma"][0]),
        "maps": reports,
        "maxRelative": max(reports[str(j)]["relative"] for j in range(7, 13)),
        "maxViolation": max(reports[str(j)]["maxViolation"] for j in range(7, 13)),
    }


def prepare(folder, verify):
    path = folder / "frozen.json"
    data = path.with_suffix(".npz")
    if not verify and (path.exists() or data.exists()):
        raise FileExistsError(path)
    info = {
        "registration": REG,
        "training": META["training"],
        "questions": io.sha(folder / "questions.npz"),
    }
    raw = io.load(SOURCE, info["training"])
    y = targets(TRAIN)[0].ravel()
    if verify:
        if json.loads(path.read_text()) != {**info, "raw": io.sha(data)}:
            raise ValueError(
                "Different training, questions, registration or coefficients"
            )
        values = io.load(path, io.sha(path))
    else:
        values = produce(raw, y)
    proof = audit(raw, y, values)
    if not verify:
        with redirect_stdout(sys.stderr):
            io.save(path, info, values)
    return {**info, "coefficients": io.sha(data), **proof}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["fit", "verify"])
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            prepare(args.folder, args.command == "verify"),
            allow_nan=False,
            sort_keys=True,
        )
    )
