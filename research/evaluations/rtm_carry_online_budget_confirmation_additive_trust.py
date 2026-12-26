"""R5599. Redistribute the fixed raw decision's intercept using separate extra readouts."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_confirmation_branch_trust as base
import torch

from research.runtime import rtm_hypothesis_addition as add

s = base.s
source = base.source
REG = base.REG
LOCK = "6a55bcf165514f19391d401125c8b00d10ef58e5efd542d81fef8c2ea60aa1e5"
DEST = source.ROOT / "rtm-autoresearch-5599-confirmation-additive-trust.json"
VIEWS = s.VIEWS[:6]
M = len(VIEWS)
LEARNED = (*VIEWS, *(f"{n}.mass" for n in VIEWS))
ARMS = (*LEARNED, *(f"{n}.meanDirection" for n in VIEWS))
NAMES = (*ARMS, "direct", *s.NAMES[-7:])
DIRECT = len(ARMS)
K = add.DIM


def features(designs):
    extra = [x[..., 13:] for x in designs[:M]]
    return (*extra, *(x.sum(-1, keepdims=True) for x in extra))


def direct(designs, key, tables):
    phi = designs[base.RAW]
    pi = base.routed(phi, key, tables)
    d = phi[..., 0]
    assert d.max() <= 0.5 + 1e-12
    return pi, d


def train(stats, tables, fold, designs, key, ids, x, y, weight):
    pairs, loss, totals = stats
    pi, d = direct(designs, key, tables)
    p0 = np.einsum("rnk,rnk->rn", x, pi[:, ids])
    g, q = s.prev.moments(x, y, weight, ids)
    q -= s.prev.product(g, pi.reshape(-1, 6))
    # The old intercept is held fixed for every request in this training fold.
    center = tables[key, 0]
    for n, psi in enumerate(features(designs)):
        j = psi.shape[-1]
        phi = np.zeros_like(designs[0])
        phi[..., :j] = psi * d[..., None]
        shift = (
            phi[..., :j] @ s.CHECK[:j] - phi[..., :j].sum(-1, keepdims=True) * center
        )
        pred = p0 + np.einsum("rnk,rnk->rn", x, shift[:, ids])
        delta = weight * (pred - p0) * (pred + p0 - 2 * y)
        base.accumulate(pairs, loss, fold, n, phi, g, q, key, ids, delta)
        if n < M:
            for r in range(4):
                take = key[ids] == r
                totals[fold, r, n] += np.einsum(
                    "rn,rnj->j", weight[:, take], phi[:, ids[take], :j]
                )


def fit_cell(h, q, loss, c, j):
    check = (s.CHECK[:j, 1:] - c[1:]).ravel()
    h = h[: 5 * j, : 5 * j]
    q = q[:j]
    err = abs(float(check @ h @ check - 2 * q.ravel() @ check - loss))
    assert err < 1e-10
    live = np.flatnonzero(np.diag(h).reshape(j, 5).any(1) | q.any(1))
    col = (5 * live[:, None] + np.arange(5)).ravel()
    out = np.broadcast_to(c, (K, 6)).copy()
    out[live], gap, it = add.solve(
        h[np.ix_(col, col)], q[live], c, s.PENALTY, tol=base.TOL
    )
    return out, {"active": len(live), "gap": gap, "iterations": it, "momentError": err}


def fit(stats, direct_beta, diag):
    pairs, loss, totals = stats
    z = np.empty((4, 4, len(LEARNED), K, 6))
    mean = np.empty((4, 4, M, 6))
    for fold, panel in enumerate(pairs):
        for n, seq in enumerate(panel):
            for r, (h, q) in enumerate(seq):
                c = direct_beta[fold, r, 0]
                j = K if n < M else 1
                z[fold, r, n], info = fit_cell(h, q, loss[fold, n, r], c, j)
                diag.append({"fold": fold, "view": LEARNED[n], "route": r, **info})
                if n < M:
                    wt = totals[fold, r, n]
                    mean[fold, r, n] = wt @ z[fold, r, n] / wt.sum() if wt.sum() else c
    return {"z": z, "mean": mean, "trainingMass": totals.sum(-1)}


def decisions(designs, key, direct_beta, z, mean):
    pi, d = direct(designs, key, direct_beta)
    values = np.empty((len(ARMS), *pi.shape))
    psi = features(designs)
    for r in range(4):
        take = key == r
        if not take.any():
            continue
        c = direct_beta[r, 0]
        args = (pi[:, take], d[:, take], c)
        # Disable the extra signal and, independently, disable the learned movement.
        u = psi[0][:, take]
        np.testing.assert_array_equal(add.apply(*args, u * 0, z[r, 0]), args[0])
        np.testing.assert_array_equal(
            add.apply(*args, u, np.broadcast_to(c, (K, 6))), args[0]
        )
        for n, v in enumerate(psi):
            j = v.shape[-1]
            values[n][:, take] = add.apply(*args, v[:, take], z[r, n, :j])
            if n < M:
                mass = psi[M + n][:, take]
                values[2 * M + n][:, take] = add.apply(*args, mass, mean[r, n, None])
                # The total variation in weights cannot exceed the reallocated mass.
                moved = abs(values[n][:, take] - args[0]).sum(-1) / 2
                assert (moved <= args[1] * mass[..., 0] + 1e-12).all()
    return np.concatenate((values, pi[None]))


def study_type(answer, direct_beta):
    class Study(base.RoutedStudy):
        names = NAMES
        observed = answer

        def storage(self):
            return (
                base.conditional.storage(len(LEARNED), 4),
                np.zeros((4, len(LEARNED), 4)),
                np.zeros((4, 4, M, K)),
            )

        def collect(self, fold, *args):
            train(self.stats, direct_beta[fold], fold, *args)

        def predict(self, fold, designs, key, current, first):
            direct = self.select(direct_beta, fold)
            z = self.select(self.beta["z"], fold)
            mean = self.select(self.beta["mean"], fold)
            rates = decisions(designs, key, direct, z, mean)
            return rates, rates[:, :, current]

    return Study


@torch.no_grad()
def report(root):
    observed = base.inputs()
    assert source.sha(base.DEST) == LOCK
    parent = json.loads(base.DEST.read_text())
    assert parent["solved"] and parent["primary"] == "branch.rawOuter"
    direct_beta = np.asarray(parent["beta"])[:, :4, base.RAW]
    diag = []
    data, params, ref = s.s.g.evaluate(
        root, study_type(observed, direct_beta), fit=lambda z: fit(z, direct_beta, diag)
    )
    assert len(diag) == 4 * 4 * len(LEARNED)
    solved = max(d["gap"] for d in diag) <= 1e-6
    for key, v in data.items():
        old = parent[key]
        for axis in ("blocks", "guards"):
            target = np.asarray(old[axis])[..., [base.RAW, *range(-7, 0)]]
            err = float(abs(np.asarray(v[axis])[..., DIRECT:] - target).max())
            assert err < 1e-12
            v["errors"][axis + "R5598"] = err
        v["required"] = base.threshold(v, old, 0)
        excl = np.asarray(v["excluding"])
        v["excludingGain"] = (excl[:, 0] - excl[:, DIRECT]).tolist()
        v["pass"] = bool(
            solved
            and v["means"][0] > v["required"]
            and not v["harm"][0]
            and min(v["excludingGain"]) > 0
        )
    return {
        "run": 5599,
        "registration": REG,
        "source": LOCK,
        "observed": base.conditional.INPUT,
        "actions": s.prev.ACTIONS,
        "names": NAMES,
        "primary": NAMES[0],
        "penalty": s.PENALTY,
        "tolerance": base.TOL,
        "solved": solved,
        "windows": ref["windows"],
        "learned": LEARNED,
        "params": {k: t.tolist() for k, t in params.items()},
        "fit": diag,
        "axes": {
            "z": "excluded panel, partition, learned, extra feature (0 only for mass), action",
            "mean": "excluded panel, partition, view, action",
            "trainingMass": "excluded panel, partition, view",
            "histories": "panel history name",
            "phaseWeights": "initial or refresh, all but last seven names, action",
            "blocks": "panel environment schedule error family name",
            "guards": "environment schedule error window name",
        },
        "pass": all(v["pass"] for v in data.values()),
        **data,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    torch.set_num_threads(1)
    doc = report(parser.parse_args().root)
    s.s.r.pool.prev.cache.write(DEST, doc)
    print(doc["solved"], doc["pass"])
