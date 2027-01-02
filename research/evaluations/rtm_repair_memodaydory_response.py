"""Direct approximations to the input-dependent response of a Dory write."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
from rtm_repair_memodaydory_budget import META as PREVIOUS
from rtm_repair_memodaydory_mistake_prepare import TRAIN, design, targets

META = {
    "registration": "a592b51ac2d86b3f2b9e67c0b162ffef3ad2868b",
    "training": PREVIOUS["training"],
    "budget": "09608c0360319fcab62d32efb8f2a33072eddf73cf03fb9cb4be0b3a578abd1a",
    "trainingOnly": True,
    "features": ["plain", "drop"],
    "estimates": ["average", "ridge"],
    "penalty": 0.1,
}


def fit_and_apply(
    features, training_jac, training_base_norms, basis, coef, hold_features, hold_norms
):
    """Only the fitting split supplies derivatives. Return the held-out movement and response."""
    d = basis.shape[1]
    u = features[:, :d]
    query = hold_features[:, :d]
    jac = training_jac @ basis.T
    sigma = np.sqrt(np.square(jac).sum() / len(jac))
    if (
        not np.isfinite(sigma)
        or sigma <= 0
        or (hold_norms <= 0).any()
        or (training_base_norms <= 0).any()
    ):
        raise ValueError("Degenerate writer")
    B = u.T @ np.linalg.solve(u @ u.T + META["penalty"] * np.eye(len(u)), jac)
    answer = query @ B
    response = np.stack([np.broadcast_to(jac.mean(0), answer.shape), answer])
    step = []
    for m in range(2):
        x, q = features, hold_features
        if m:
            x = np.column_stack([u, features[:, -1]])
            q = np.column_stack([query, hold_features[:, -1]])
        # Fold the training feature product into one 4-column matrix.
        w = (x.T @ coef[m]) / sigma
        if (np.linalg.norm(x @ w, axis=1) > 0.05 * training_base_norms + 1e-8).any():
            raise ValueError("Writer no longer respects training limits")
        move = q @ w
        ratio = 0.05 * hold_norms / np.maximum(np.linalg.norm(move, axis=1), 1e-12)
        step.append(move * np.minimum(1, ratio)[:, None])
    return np.stack(step), response


def predict(raw, group, prior):
    x, h, base, pre = (np.asarray(raw[k], float) for k in ("x", "norm", "base", "pre"))
    if (
        group.shape != (64,)
        or not np.array_equal(np.sort(group), np.repeat(np.arange(8), 8))
        or not np.array_equal(group[::2], group[1::2])
        or pre.ndim != 2
        or pre.shape[0] != 64
        or x.shape != (64, 2 * pre.shape[1] + 1)
        or h.shape != (64,)
        or base.shape != (64,)
        or prior["basis"].shape != (8, 4, pre.shape[1])
        or prior["coef"].shape != (8, 3, 2, 56, 4)
        or not all(
            np.isfinite(a).all()
            for a in (x, h, base, pre, prior["coef"], prior["basis"])
        )
    ):
        raise ValueError("Incomplete or invalid training record")
    step = np.full((2, 64, 4), np.nan)
    response = np.full_like(step, np.nan)
    for k in range(8):
        train = group != k
        step[:, ~train], response[:, ~train] = fit_and_apply(
            x[train],
            pre[train],
            h[train],
            prior["basis"][k],
            prior["coef"][k, 2],
            x[~train],
            h[~train],
        )
    scores = base + np.einsum("mnd,end->men", step, response)
    if not np.isfinite(scores).all():
        raise ArithmeticError("Nonfinite correction")
    return {"scores": scores, "step": step, "response": response}


def evaluate(b, y, prior, arrays, width=3072):
    internal = prior["scores"][2, :, 2]
    s = np.concatenate((arrays["scores"], internal[:, None]), axis=1)
    good = (s > 0) == y
    conflict = np.repeat(y[::2] != y[1::2], 2)
    base = (b > 0) == y

    def count(v):
        return v.sum(-1)

    hit = count(good)
    rescued = count(good & ~base)
    harmed = count(~good & base)
    np.testing.assert_array_equal(hit, base.sum() + rescued - harmed)
    agreement = count((s > 0) == (internal[:, None] > 0))
    rmse = np.sqrt(np.square(s - internal[:, None]).mean(-1))
    gap = int(hit[1, 1] - hit[1, 2])
    sizes = []
    for blocks in (2, 1):
        first = 4 * (width * blocks + 1)
        sizes.append([first + 4, first + 4 * width, first + 4 * width])
    return {
        "trainingOnly": True,
        "features": META["features"],
        "order": [*META["estimates"], "tangent"],
        "base": int(base.sum()),
        "hits": hit.tolist(),
        "conflict": count(good[..., conflict]).tolist(),
        "invariant": count(good[..., ~conflict]).tolist(),
        "rescued": rescued.tolist(),
        "harmed": harmed.tolist(),
        "agreement": agreement.tolist(),
        "rmse": rmse.tolist(),
        "parameters": sizes,
        "fp32Bytes": (4 * np.asarray(sizes)).tolist(),
        "keepDirect": bool(gap >= 0 or (agreement[1, 1] >= 60 and abs(gap) <= 1)),
    }


def run(command, folder, digest=None):
    raw = io.load(folder / "train.json", META["training"])
    prior = io.load(folder / "budget.json", META["budget"])
    group = np.repeat(design(TRAIN)[1].ravel() // 4, 2)
    path = folder / "response.json"
    if command == "freeze":
        # Explicitly omit the earlier predictions from the approximation fit.
        io.save(
            path, META, predict(raw, group, {k: prior[k] for k in ("basis", "coef")})
        )
        return
    if command != "verify" or not digest:
        raise ValueError("A sealed digest is required")
    from rtm_repair_memodaydory_responsecheck import verify

    arrays = io.load(path, digest)
    if json.loads(path.read_text()) != {
        **META,
        "raw": io.sha(path.with_suffix(".npz")),
    }:
        raise ValueError("Different inputs")
    audit = verify(raw, group, prior, arrays)
    if not audit["reproduced"]:
        raise ArithmeticError("Direct control not verified")
    y = targets(TRAIN)[0].ravel()
    return {
        "seal": digest,
        "audit": audit,
        "result": evaluate(raw["base"], y, prior, arrays),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["freeze", "verify"])
    p.add_argument("folder", type=Path)
    p.add_argument("seal", nargs="?")
    a = p.parse_args()
    output = run(a.command, a.folder, a.seal)
    if output is not None:
        print(json.dumps(output, sort_keys=True, allow_nan=False))
