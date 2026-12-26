"""R5196. Optimize action distributions with a training-mean prediction penalty."""

import argparse
import json
import sys
from pathlib import Path

import clarabel
import numpy as np
import rtm_carry_online_budget_gate_cellaverage as avg
import torch
from scipy import sparse

REG = "e184d02ef431818bd755ef7f049ebf4532b1916b"
model, fit, cross = avg.model, avg.fit, avg.cross
capacity = fit.cone.capacity
SCALE = 1e6


def difference(counts):
    weights = counts / np.maximum(counts.sum(-1, keepdims=True), 1)
    weights[counts.sum(-1) == 0, 4] = 1
    center = sparse.block_diag(
        [np.eye(9) - w[None] for w in np.tile(weights, (2, 1))], format="csc"
    )
    center.eliminate_zeros()
    return sparse.kron(center, sparse.eye(5), format="csc")


def setup(b, c, target, active):
    linear = b[:, active] * SCALE
    square = c[:, active] * SCALE
    n = 5 * int(active.sum())
    cap = sparse.kron(sparse.eye(n // 5), np.ones((1, 5)), format="csc")
    blocks = [-sparse.eye(n), cap]
    rhs = [np.zeros(n), np.ones(n // 5)]
    cones = [clarabel.NonnegativeConeT(n + n // 5)]
    pos = []
    offset = n + n // 5
    for l, q, t in zip(linear, square, target * SCALE, strict=True):
        eig, vec = np.linalg.eigh(q)
        assert eig.min() > -1e-7
        rows, cols = np.nonzero(eig > 0)
        root = np.sqrt(eig[rows, cols, None]) * vec[rows, :, cols]
        sub = sparse.coo_matrix(
            (
                -2 * root.ravel(),
                (
                    np.repeat(np.arange(len(rows)), 5),
                    (rows[:, None] * 5 + np.arange(5)).ravel(),
                ),
            ),
            shape=(len(rows), n),
        )
        top = -l.reshape(1, -1)
        blocks.extend([top, top, sub])
        rhs.append(np.r_[1 - t, -1 - t, np.zeros(len(rows))])
        pos.append(offset)
        cones.append(clarabel.SecondOrderConeT(2 + len(rows)))
        offset += 2 + len(rows)
    A = sparse.vstack(blocks, format="csc")
    A.eliminate_zeros()
    return A, np.concatenate(rhs), cones, np.array(pos)


def optimize(problem, active, H, b, x0):
    A, rhs, cones, pos = problem
    live = np.repeat(active, 5)
    fixed = x0.copy()
    fixed[live] = 0.0
    linear = (2 * (H @ fixed) - b)[live] * SCALE
    P = (2 * SCALE * H[live][:, live]).tocsc()
    P.eliminate_zeros()
    config = clarabel.DefaultSettings()
    config.verbose = False
    config.max_threads = 1
    config.direct_solve_method = "qdldl"
    config.equilibrate_enable = False
    config.max_iter = 200
    config.tol_gap_abs = config.tol_gap_rel = config.tol_feas = 1e-9
    sol = clarabel.DefaultSolver(P, linear, A, rhs, cones, config).solve()
    z = fixed.copy()
    z[live] = capacity.project(np.asarray(sol.x))
    dual = np.asarray(sol.z)
    return z, np.maximum(0.0, dual[pos] + dual[pos + 1]), str(sol.status)


def train(groups, counts, main, x0, lower, targets):
    b, c = [
        torch.cat(v).numpy()
        for v in zip(*(cross.support.aggregate(g) for g in groups), strict=True)
    ]
    c = (c + c.swapaxes(-1, -2)) * 0.5
    active = (b != 0).any((0, 2)) | (c != 0).any((0, 2, 3))
    floor = min(lower, lower / 2)
    target = targets.numpy() + floor
    x0 = x0.numpy().ravel()
    assert abs(capacity.margin(b, c, targets.numpy(), x0).min() - lower) < 1e-12
    problem = setup(b, c, target, active)
    D = difference(counts.numpy())
    C = sparse.block_diag(list(c[main].mean(0)), format="csc")
    penalty = D.T @ C @ D
    linear = b[main].mean(0).ravel()
    outputs = {}
    for name, lam in (("unpenalized", 0.0), ("penalized", 1.0)):
        H = C + lam * penalty
        z, dual, status = optimize(problem, active, H, linear, x0)
        obj = float(z @ (linear - H @ z))
        # Tangent of the Lagrangian on the product of action simplexes.
        slopes, _ = capacity.tangent(b, c, target, z)
        slope = linear - 2 * (H @ z) + dual @ slopes
        margin = capacity.margin(b, c, target, z)
        gap = float(
            dual @ margin
            + (slope.reshape(-1, 5).max(1).clip(0) - (slope * z).reshape(-1, 5).sum(1))[
                active
            ].sum()
        )
        table = torch.from_numpy(z.reshape(24, 9, 5))
        delta = table - avg.tables(table, counts)["average"]
        raw = torch.cat([fit.witness.evaluate(g, table) for g in groups]).numpy()
        var = -torch.cat(
            [
                fit.witness.evaluate(
                    [(s, q, r, torch.zeros_like(l), v) for s, q, r, l, v in g], delta
                )
                for g in groups
            ]
        ).numpy()
        err = max(
            abs(raw - target - margin).max(),
            abs(var[main].mean() - z @ (penalty @ z)),
            abs(obj - (raw - lam * var)[main].mean()),
        )
        assert err < 1e-12 and margin.min() >= -1e-12, (
            name,
            status,
            err,
            margin.min(),
            gap,
        )
        assert np.array_equal(z.reshape(-1, 5)[~active], x0.reshape(-1, 5)[~active])
        outputs[name] = {
            "point": capacity.sparse(z),
            "dual": dual.tolist(),
            "solver": status,
            "gap": gap,
            "objective": obj,
            "variance": float(var[main].mean()),
            "raw": raw.tolist(),
            "error": float(err),
            "slack": float(margin.min()),
        }
    return {
        "floor": floor,
        "active": int(active.sum()),
        "counts": counts.tolist(),
        **outputs,
    }


def report(folder):
    source = model.ray.source("5186-gate-maskfit")
    meta, panels, expanded = cross.load(folder)
    keys = source["keys"]
    assert keys == [f"R{v}/{k}" for v in meta["series"] for k in meta["keys"]]
    main = np.array([k.endswith("/all") for k in keys])
    targets = [fit.witness.targets(panels[j : j + 4], meta["keys"]) for j in (0, 4, 8)]
    training = {}
    results = {}
    for a, arm in enumerate(cross.ARMS):
        prev = source["results"][arm]
        entries = prev["records"]["after"]
        records = {}
        scores = {"penalized": {}, "unpenalized": {}}
        for mode in cross.MODES:
            reads = model.study.masked(panels, a, mode, 6)
            records[mode] = []
            for h, r in enumerate(entries[mode]):
                tx = [j for j in range(3) if j != h]
                assert r["fit"] == [4 * j + i for j in tx for i in range(4)]
                assert r["test"] == list(range(h * 4, h * 4 + 4))
                key = r["certificate"]
                cert = source["certificates"][key]
                x = fit.witness.point(cert["point"], 24, 9)
                cuts = x.new_tensor(r["cuts"])

                def part(i, reads=reads, cuts=cuts):
                    return cross.support.cells(expanded[i], reads[i], cuts)

                if mode == "off":
                    assert (
                        key == entries["internal"][h]["certificate"]
                        and r["cuts"] == entries["internal"][h]["cuts"]
                    )
                    assert key in training
                else:
                    counts = avg.histogram([reads[i] for i in r["fit"]], cuts)
                    if key not in training:
                        groups = [[part(j * 4 + i) for i in range(4)] for j in tx]
                        training[key] = train(
                            groups,
                            counts,
                            main.reshape(3, 24)[tx].flatten(),
                            x,
                            cert["lower"],
                            torch.cat([targets[j] for j in tx]),
                        )
                    assert counts.tolist() == training[key]["counts"]
                held = [part(i) for i in r["test"]]
                raw = {}
                error = 0.0
                for name, d in scores.items():
                    z = fit.witness.point(training[key][name]["point"], 24, 9)
                    plans = {mode: z}
                    if mode in ("internal", "direct"):
                        plans[mode + "Mean"] = avg.tables(z, counts)["average"]
                    raw[name] = {}
                    for label, table in plans.items():
                        val = torch.stack(
                            [4 * fit.witness.evaluate([g], table) for g in held]
                        )
                        if mode in ("internal", "direct", "off"):
                            rt = torch.stack(
                                [
                                    fit.runtime(
                                        expanded[i],
                                        a,
                                        mode,
                                        cuts,
                                        table,
                                        True,
                                        model.prior.factory,
                                    )
                                    for i in r["test"]
                                ]
                            )
                            error = max(error, float((rt - val).abs().max()))
                        d.setdefault(label, []).append(val.numpy())
                        raw[name][label] = val.tolist()
                assert error < 1e-12
                records[mode].append(
                    {"certificate": key, "scores": raw, "error": error}
                )
            print(arm, mode, len(training), file=sys.stderr, flush=True)
        stats = {}
        for name, d in scores.items():
            full = {k: np.concatenate(v) for k, v in d.items()}
            for key in ("fixed", "odds"):
                full[key] = (
                    np.array(prev["after"]["means"][key])
                    .reshape(3, 24)
                    .repeat(4, axis=0)
                )
            stats[name] = cross.fit.previous.summarize(full, main)
        results[arm] = {"records": records, **stats}
    return {
        "run": 5196,
        "registration": REG,
        "source": model.prior.LOCK,
        "keys": keys,
        "clarabel": clarabel.__version__,
        "training": training,
        "results": results,
        "controls": source["controls"],
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--folder", type=Path, required=True)
    torch.set_num_threads(1)
    print(
        json.dumps(report(parser.parse_args().folder), sort_keys=True, allow_nan=False)
    )
