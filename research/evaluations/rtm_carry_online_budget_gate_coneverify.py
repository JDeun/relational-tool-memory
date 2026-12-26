"""R5183. Resolve the open R5180 cases with second-order cones and row certificates."""

import argparse
import json
import sys
from pathlib import Path

import clarabel
import numpy as np
import rtm_carry_online_budget_gate_twostage as trial
import scipy
import torch
from scipy import sparse

REG = "8ce7101ae55beb17ac086d14aab11483a3a8dc84"
LOCK = "a0c4960dfa3df21f3a29322f5a1e0aae1a099ac3a5be7df08a87205748ebdbd8"
cross = trial.cross
basis = cross.basis
witness = trial.pooled.witness
capacity = trial.capacity


def cone_solve(b, c, target):
    nstate = b.shape[1]
    n = 5 * nstate
    size = n + 1
    scale = capacity.SCALE
    cap = sparse.kron(sparse.eye(nstate), np.ones((1, 5)), format="csc")
    blocks = [
        sparse.hstack(
            (sparse.vstack((-sparse.eye(n), cap)), sparse.csc_matrix((n + nstate, 1)))
        )
    ]
    rhs = [np.r_[np.zeros(n), np.ones(nstate)]]
    cones = [clarabel.NonnegativeConeT(n + nstate)]
    start = n + nstate
    positions = []
    for linear, square, t in zip(b * scale, c * scale, target * scale, strict=True):
        # s = linear.x - t - margin. Encode (s+1,s-1,2Rx) in a Lorentz cone.
        eig, vec = np.linalg.eigh(square)
        assert eig.min() > -1e-7
        root = np.sqrt(np.maximum(0, eig))[..., None] * vec.swapaxes(1, 2)
        row, col = np.nonzero(eig > 0)
        indices = 5 * row[:, None] + np.arange(5)
        sub = sparse.coo_matrix(
            (
                -2 * root[row, col].ravel(),
                (np.repeat(np.arange(len(row)), 5), indices.ravel()),
            ),
            shape=(len(row), size),
        )
        top = sparse.csr_matrix(np.r_[-linear.ravel(), 1.0][None])
        blocks.extend([top, top, sub])
        rhs.append(np.r_[1.0 - t, -1.0 - t, np.zeros(len(row))])
        positions.append(start)
        start += 2 + len(row)
        cones.append(clarabel.SecondOrderConeT(2 + len(row)))
    A = sparse.vstack(blocks, format="csc")
    A.eliminate_zeros()
    config = clarabel.DefaultSettings()
    config.verbose = False
    config.equilibrate_enable = False
    config.max_threads = 1
    config.direct_solve_method = "qdldl"
    config.max_iter = 200
    config.tol_gap_abs = config.tol_gap_rel = config.tol_feas = 1e-9
    solution = clarabel.DefaultSolver(
        sparse.csc_matrix((size, size)),
        np.r_[np.zeros(n), -1.0],
        A,
        np.concatenate(rhs),
        cones,
        config,
    ).solve()
    x = capacity.project(np.array(solution.x[:-1]))
    dual = np.asarray(solution.z)
    weights = np.maximum(0.0, dual[positions] + dual[np.array(positions) + 1])
    assert weights.sum() > 0
    return x, weights / weights.sum(), str(solution.status), int(solution.iterations)


def certify(groups, target):
    b, c = [
        torch.cat(v).numpy()
        for v in zip(*(cross.support.aggregate(g) for g in groups), strict=True)
    ]
    assert abs(c - c.swapaxes(-1, -2)).max() < 1e-12
    c = (c + c.swapaxes(-1, -2)) * 0.5
    x, weights, status, iterations = cone_solve(b, c, target.numpy())
    low = float(capacity.margin(b, c, target.numpy(), x).min())
    slope, intercept = capacity.tangent(b, c, target.numpy(), x)
    correction = (
        (max(0.0, -float(np.linalg.eigvalsh(c).min())) + 1e-16) * 2 * b.shape[1]
    )
    high = float(
        weights @ intercept
        + (weights @ slope).reshape(-1, 5).max(1).clip(0).sum()
        + correction
    )
    assert low <= high + 1e-12
    # Recompute the support plane on the original, unmerged losses.
    prob = witness.point(capacity.sparse(x), 24, 9).requires_grad_()
    values = torch.cat([witness.evaluate(g, prob) for g in groups]) - target
    f = values @ torch.from_numpy(weights)
    gradient = torch.autograd.grad(f, prob)[0]
    upper = (
        float(
            (
                f - (gradient * prob).sum() + gradient.amax(-1).clamp_min(0).sum()
            ).detach()
        )
        + correction
    )
    lower = float(values.detach().min())
    error = max(abs(upper - high), abs(lower - low))
    assert error < 1e-12
    decision = "unresolved"
    if min(low, lower) > witness.LIMIT:
        decision = "feasible"
    if max(high, upper) < -witness.LIMIT:
        decision = "infeasible"
    return {
        "decision": decision,
        "solver": status,
        "iterations": iterations,
        "point": capacity.sparse(x),
        "weights": weights.tolist(),
        "margins": values.detach().tolist(),
        "lower": lower,
        "upper": upper,
        "correction": correction,
        "error": error,
    }


def report(folder, path):
    assert basis.t.sha(path) == LOCK
    ref = json.loads(path.read_text())
    assert ref["registration"] == trial.REG
    meta, panels, expanded = cross.load(folder)
    target = torch.cat(
        [witness.targets(panels[j : j + 4], meta["keys"]) for j in (0, 4, 8)]
    )
    assert target.tolist() == ref["targets"]
    results = {}
    for a, arm in enumerate(cross.ARMS[:2]):
        key = f"{arm}/internal"
        results[key] = {}
        for name in ("product", "difference"):
            old = ref["results"][key][name]
            reads = trial.signals(panels, a, "internal", name == "product")
            cuts = cross.pooled.calibration(reads)
            assert cuts.tolist() == old["cuts"] and old["fixedMiddle"]
            parts, offset = zip(
                *(
                    trial.freeze(cross.support.cells(x, y, cuts))
                    for x, y in zip(expanded, reads, strict=True)
                ),
                strict=True,
            )
            fixed = torch.stack(offset).reshape(3, 4, 24).mean(1).flatten()
            test = certify([parts[i : i + 4] for i in (0, 4, 8)], target - fixed)
            if name == "product":
                assert test["decision"] == old["test"]["status"]
            else:
                assert old["test"]["status"] == "unresolved"
            results[key][name] = test
            print(
                key,
                name,
                test["decision"],
                test["lower"],
                test["upper"],
                file=sys.stderr,
                flush=True,
            )
    return {
        "run": 5183,
        "registration": REG,
        "source": LOCK,
        "keys": ref["keys"],
        "scipy": scipy.__version__,
        "clarabel": clarabel.__version__,
        "results": results,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument(
        "--input", type=Path, default=basis.t.path("5180-gate-twostage.json")
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(report(args.folder, args.input), sort_keys=True, allow_nan=False))
