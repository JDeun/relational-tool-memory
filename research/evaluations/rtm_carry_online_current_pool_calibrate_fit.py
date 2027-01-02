"""R2660–2663. Calibrate variation across histories by cross-fitting final heads only."""

import json
import sys
from contextlib import redirect_stdout

import numpy as np
import rtm_carry_online_current_pool_propagate_fit as prev
import torch

PATH = prev.PATH.with_name("rtm-autoresearch-2663-calibrate.json")
HEADS = "6479823628abda626636b73ae6a67a8111d2164eb62a8d30719641f4791125ba"
SEED = 266001


def partition():
    return np.random.default_rng(SEED).permutation(128).reshape(8, 16)


def solve(parts, held=None):
    gram, rhs, penalty = (
        sum(column)
        for column in zip(*(p for j, p in enumerate(parts) if j != held), strict=True)
    )
    assert penalty > 0
    return np.linalg.solve(gram + penalty * np.eye(len(rhs)), rhs).reshape(2, -1)


def coefficient(folds):
    numerator, denominator = np.sum(folds, axis=0)
    assert denominator >= 0 and np.isfinite([numerator, denominator]).all()
    return float(np.clip(numerator / denominator, 0, 1)) if denominator else 0.0


def crossfit(x, values, k, delta, resid, weight, groups, head):
    def matrix(ids, mask):
        return prev.design(x[ids], {key: v[ids] for key, v in values.items()}, k)[mask]

    selected = np.any(delta != 0, axis=-1)
    parts = []
    for ids in groups:
        mask = selected[ids]
        z = matrix(ids, mask)
        root = np.sqrt(weight[ids][mask])
        scale = delta[ids][mask] * root[:, None]
        a = np.concatenate([z * s[:, None] for s in scale.T], axis=1)
        parts.append(
            (a.T @ a, a.T @ (resid[ids][mask] * root), 0.01 * float((scale**2).sum()))
        )
    check = float(abs(solve(parts) - head).max())
    assert check < 1e-10
    out = np.zeros_like(resid)
    for j, ids in enumerate(groups):
        mask = selected[ids]
        z = matrix(ids, mask)
        q = prev.simplex(z @ solve(parts, j).T)
        result = out[ids]
        result[mask] = (q[:, :2] * delta[ids][mask]).sum(-1)
        out[ids] = result
    return out, check


def fit(batch, lock):
    assert lock == HEADS
    heads, source = prev.load(lock)
    x, values, d, resid = prev.base.prepare(batch)
    f = batch[0] + d
    q = prev.branches(source, False)
    np.testing.assert_allclose(q[..., 2], f, atol=1e-11, rtol=0)
    delta = q[..., :2] - f[..., None]
    weight = np.broadcast_to(prev.train.W[None, :, None, None] / 4, d.shape)
    groups = partition()
    scores = {}
    errors = {}
    for k in prev.NAMES:
        scores[k], errors[k] = crossfit(
            x, values, k, delta, resid, weight, groups, heads[k]
        )
    anchor = scores["constant"]
    rows = {}
    for k, v in scores.items():
        shift = v - anchor
        folds = [
            [
                float((weight[g] * shift[g] * (resid[g] - anchor[g])).sum()),
                float((weight[g] * shift[g] ** 2).sum()),
            ]
            for g in groups
        ]
        rate = coefficient(folds)
        loss = [
            float(np.average((resid - anchor - t * shift) ** 2, weights=weight))
            for t in (0, rate, 1)
        ]
        assert loss[1] <= min(loss[0], loss[2]) + 1e-13
        rows[k] = {"moments": folds, "rate": rate, "loss": loss, "headError": errors[k]}
    return {
        "run": 2663,
        "heads": lock,
        "seed": SEED,
        "groups": groups.tolist(),
        "rows": rows,
    }


def load(lock):
    assert prev.data.model.sha(PATH) == lock
    doc = json.loads(PATH.read_text())
    assert doc["run"] == 2663 and doc["heads"] == HEADS and doc["seed"] == SEED
    assert doc["groups"] == partition().tolist() and set(doc["rows"]) == set(prev.NAMES)
    rates = {}
    for k, row in doc["rows"].items():
        assert np.shape(row["moments"]) == (8, 2) and row["headError"] < 1e-10
        rates[k] = coefficient(row["moments"])
        assert rates[k] == row["rate"]
    assert rates["constant"] == 0
    return rates


if __name__ == "__main__":
    torch.set_num_threads(1)
    with redirect_stdout(sys.stderr):
        result = fit(prev.train.paths(), sys.argv[1])
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
