"""R5191. Fit a distinct fallback fraction per occupied masked memory cell."""

import argparse
import json
from pathlib import Path

import clarabel
import numpy as np
import rtm_carry_online_budget_gate_fallback as prior
import rtm_carry_online_budget_gate_raybound as ray
import torch
from scipy import sparse

REG = "c316fc7043edd0f67a68364f12a675044e4d60be"
fit, cross, study = prior.fit, prior.cross, prior.study
SCALE = 1e6


def solve(slack, linear, bend, main):
    """Maximize mean gain under concave diagonal quadratic constraints."""
    n = linear.shape[1]
    assert bend.min() >= -1e-12 and n > 0 and main.any()
    bend = np.maximum(0.0, bend)
    I = sparse.eye(n, format="csc")
    blocks = [-I, I]
    cones = [clarabel.NonnegativeConeT(2 * n)]
    rhs = [np.zeros(n), np.ones(n)]
    pos = []
    offset = 2 * n
    for s, b, c in zip(slack, linear, bend, strict=True):
        # The Lorentz constraint encodes s + b.t >= sum(c * t**2).
        idx = np.flatnonzero(c > 0)
        pos.append(offset)
        blocks.extend([-b[None], -b[None], -2 * sparse.diags(np.sqrt(c[idx])) @ I[idx]])
        rhs.append(np.r_[s + 1, s - 1, np.zeros(len(idx))])
        cones.append(clarabel.SecondOrderConeT(len(idx) + 2))
        offset += 2 + len(idx)
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.max_threads = 1
    settings.direct_solve_method = "qdldl"
    settings.max_iter = 250
    settings.equilibrate_enable = False
    settings.tol_gap_abs = settings.tol_gap_rel = settings.tol_feas = 1e-10
    result = clarabel.DefaultSolver(
        sparse.diags(2 * bend[main].mean(0), format="csc"),
        -linear[main].mean(0),
        sparse.vstack(blocks, format="csc"),
        np.concatenate(rhs),
        cones,
        settings,
    ).solve()
    t = np.clip(result.x, 0.0, 1.0)
    multipliers = np.maximum(
        0.0, np.asarray(result.z)[pos] + np.asarray(result.z)[np.asarray(pos) + 1]
    )
    return t, multipliers, str(result.status)


def certificate(slack, linear, bend, main, t, dual):
    # Any nonnegative vector gives an upper bound by maximizing the Lagrangian
    # over the box. Evaluate each independent scalar quadratic exactly.
    assert (dual >= 0).all() and ((0 <= t) & (t <= 1)).all()
    weights = dual + main / main.sum()
    l = weights @ linear
    q = weights @ bend
    vertex = np.clip(np.divide(l, 2 * q, out=np.zeros_like(l), where=q > 0), 0, 1)
    top = np.maximum.reduce([np.zeros_like(q), l - q, vertex * (l - q * vertex)])
    ceiling = float(dual @ slack + top.sum())
    delta = linear @ t - bend @ (t * t)
    return float(delta[main].mean()), ceiling, float((slack + delta).min())


def mix(x, t):
    v = x.new_tensor(t).reshape(24, 9, 1)
    odds = torch.zeros_like(x)
    odds[..., 4] = 1
    return (1 - v) * x + v * odds


def coefficients(x, groups):
    b, c = (
        torch.cat(items)
        for items in zip(*(cross.support.aggregate(g) for g in groups), strict=True)
    )
    z = x.reshape(216, 5)
    d = -z.clone()
    d[:, 4] += 1
    cz = (c @ z[..., None]).squeeze(-1)
    initial = ((b - cz) * z).sum((-1, -2))
    linear = ((b - 2 * cz) * d).sum(-1)
    bend = ((c @ d[..., None]).squeeze(-1) * d).sum(-1)
    return initial.numpy(), linear.numpy(), bend.numpy()


def train(x, groups, target, lower, main):
    initial, linear, bend = coefficients(x, groups)
    margins = initial - target.numpy()
    assert abs(margins.min() - lower) < 1e-12
    floor = min(lower, lower / 2)
    slack = (margins - floor) * SCALE
    active = ((linear != 0) | (bend != 0)).any(0)
    t = np.zeros(216)
    t[active], dual, status = solve(
        slack, linear[:, active] * SCALE, bend[:, active] * SCALE, main
    )
    gain, upper, residual = certificate(
        slack, linear * SCALE, bend * SCALE, main, t, dual
    )
    z = mix(x, t)
    raw = torch.cat([fit.witness.evaluate(g, z) for g in groups]).numpy()
    err = float(abs(initial + linear @ t - bend @ (t * t) - raw).max())
    violation = float(max(0.0, floor - (raw - target.numpy()).min()))
    assert err < 1e-12 and violation < 1e-12, (status, err, violation)
    assert abs(gain - SCALE * (raw - initial)[main].mean()) < 1e-7
    return {
        "solver": status,
        "floor": floor,
        "error": err,
        "violation": violation,
        "minSlack": residual / SCALE,
        "gain": gain / SCALE,
        "ceiling": upper / SCALE,
        "active": int(active.sum()),
        "fractions": t.tolist(),
        "dual": dual.tolist(),
        "training": raw.tolist(),
    }


def report(folder, trainer=train):
    source, baseline = map(ray.source, ray.LOCKS)
    assert baseline["source"] == prior.LOCK
    meta, panels, expanded = cross.load(folder)
    keys = [f"R{v}/{k}" for v in meta["series"] for k in meta["keys"]]
    assert keys == source["keys"] and source["registration"] == study.REG
    main = np.array([k.endswith("/all") for k in keys])
    targets = [fit.witness.targets(panels[j : j + 4], meta["keys"]) for j in (0, 4, 8)]
    training = {}
    results = {}
    for a, arm in enumerate(cross.ARMS):
        prev = source["results"][arm]
        entries = prev["records"]["after"]
        records = {}
        scores = {}
        for mode in cross.MODES:
            reads = study.masked(panels, a, mode, 6)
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
                if key not in training:
                    groups = [[part(4 * j + i) for i in range(4)] for j in tx]

                    training[key] = trainer(
                        x,
                        groups,
                        torch.cat([targets[j] for j in tx]),
                        cert["lower"],
                        main.reshape(3, 24)[tx].flatten(),
                    )
                z = mix(x, training[key]["fractions"])
                held = [part(i) for i in r["test"]]
                val = torch.stack([4 * fit.witness.evaluate([g], z) for g in held])
                error = 0.0
                if mode in ("internal", "direct", "off"):
                    rt = torch.stack(
                        [
                            fit.runtime(
                                expanded[i], a, mode, cuts, z, True, prior.factory
                            )
                            for i in r["test"]
                        ]
                    )
                    error = float((val - rt).abs().max())
                assert error < 1e-12
                records[mode].append(
                    {"certificate": key, "error": error, "scores": val.tolist()}
                )
            scores[mode] = np.concatenate([e["scores"] for e in records[mode]])
        for name in ("fixed", "odds", "original", "constrained", "half"):
            means = (
                baseline["results"][arm][name]["means"]["internal"]
                if name in ("constrained", "half")
                else prev["after"]["means"]["internal" if name == "original" else name]
            )
            scores[name] = np.array(means).reshape(3, 24).repeat(4, axis=0)
        results[arm] = {
            "records": records,
            **cross.fit.previous.summarize(scores, main),
        }
    return {
        "run": 5191,
        "registration": REG,
        "sources": ray.LOCKS,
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
