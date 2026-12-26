"""R5598. Fit separate forecast mixtures at observed writes, without hindsight."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_confirmation_conditional_bound as conditional
import torch

s = conditional.s
source = conditional.source
phase = conditional.b.phase
REG = "fa533b3250134a7415a12e010c27c649421f3803"
BOUND = "3d80cd164ff823f3a0b7245f9cc527b208e53916a323a003c4bc3658332d0195"
DEST = source.ROOT / "rtm-autoresearch-5598-confirmation-branch-trust.json"
ARMS = tuple(f"{r}.{n}" for r in ("branch", "stage") for n in s.ARMS)
NAMES = (*ARMS, *s.NAMES)
RAW = s.VIEWS.index("rawOuter")
PARTS = ((0,), (1,), (2,), (3,), (0, 1), (2, 3))
TOL = 1e-12


def inputs():
    path = source.ROOT / "rtm-autoresearch-5583-confirmation-temporal-input.npz"
    assert source.sha(path) == conditional.INPUT
    assert source.sha(conditional.DEST) == BOUND
    assert source.sha(phase.precise.DEST) == phase.SOURCE
    assert source.sha(phase.DEST) == conditional.b.LOCK
    assert source.sha(s.prev.score.DEST) == s.prev.REFERENCE
    direct = json.loads(s.prev.score.DEST.read_text())
    assert direct["files"] == [source.sha(s.prev.score.onset.path(j)) for j in range(8)]
    with np.load(path) as f:
        return f["observed"]


def route(raw, answer, current, refresh, reps, inverse):
    slots = np.full(raw.shape[1], -1, dtype=int)
    slots[current] = answer
    np.testing.assert_array_equal(slots[current], answer)
    key = conditional.codes(raw, slots)[0]
    np.testing.assert_array_equal(key[current] // 2, refresh)
    np.testing.assert_array_equal(key[reps][inverse], key)
    return key


def routed(phi, key, coef):
    if key.shape != phi.shape[1:2] or not np.isin(key, np.arange(len(coef))).all():
        raise ValueError("Invalid write partitions")
    out = np.empty((*phi.shape[:-1], 6))
    for r, table in enumerate(coef):
        take = key == r
        if take.any():
            out[:, take] = s.policy.mix(phi[:, take], table)
    return out


def decisions(designs, key, beta, current, first):
    arms = [routed(phi, key, beta[:, j]) for j, phi in enumerate(designs)]
    arms.append(routed(designs[s.VIEWS.index("common")], key, beta[:, 0]))
    z = np.stack(arms)
    return z, np.concatenate((z[:, :, current], z[:1, :, first]))


def accumulate(pairs, loss, fold, n, phi, g, q, key, ids, delta):
    # Per-event moments, with the same full-sample scaling inside each partition.
    labels = np.broadcast_to(key, phi.shape[:2]).ravel()
    loss[fold, n] += np.bincount(key[ids], weights=delta.sum(0), minlength=4)
    for r in range(4):
        take = labels == r
        if take.any():
            s.policy.aggregate(
                pairs[fold][n][r], phi.reshape(-1, s.D)[take], g[take], q[take]
            )


def train(stats, fold, designs, key, ids, x, y, weight):
    g, q = s.prev.moments(x, y, weight, ids)
    a = x[..., 0]
    for n, phi in enumerate(designs):
        pred = np.einsum("rnk,rnk->rn", x, (phi @ s.CHECK)[:, ids])
        delta = weight * (pred - a) * (pred + a - 2 * y)
        accumulate(*stats, fold, n, phi, g, q, key, ids, delta)


def fit_cell(h, q, loss):
    check = s.CHECK[:, 1:].ravel()
    err = abs(float(check @ h @ check - 2 * q.ravel() @ check - loss))
    assert err < 1e-10
    live = np.flatnonzero(np.diag(h).reshape(s.D, 5).any(1) | q.any(1))
    out = np.zeros((s.D, 6))
    out[:, 0] = 1
    gap, it = 0.0, 0
    if len(live):
        col = (5 * live[:, None] + np.arange(5)).ravel()
        out[live], gap, it = s.policy.solve(
            h[np.ix_(col, col)], q[live], s.PENALTY, tol=TOL
        )
    return out, {"active": len(live), "gap": gap, "iterations": it, "momentError": err}


def fit(stats, diagnostics, locked):
    pairs, loss = stats
    shared = [[conditional.merged(seq) for seq in panel] for panel in pairs]
    audit = []
    old = s.fit((shared, loss.sum(-1)), audit, tol=TOL)
    error = float(abs(old - locked).max())
    assert error < 1e-7
    diagnostics.update(sharedCoefficientError=error, sharedFit=audit, fit=[])
    beta = np.empty((4, len(PARTS), len(s.VIEWS), s.D, 6))
    for fold, panel in enumerate(pairs):
        for n, seq in enumerate(panel):
            for j, subset in enumerate(PARTS):
                h, q = conditional.merged([seq[t] for t in subset])
                beta[fold, j, n], info = fit_cell(
                    h, q, loss[fold, n, list(subset)].sum()
                )
                diagnostics["fit"].append(
                    dict(fold=fold, view=s.VIEWS[n], route=j, **info)
                )
    return beta


class RoutedStudy(s.Study):
    def __init__(self, *args):
        super().__init__(*args)
        self.out = np.zeros((*self.out.shape[:-1], len(self.names)))
        self.usage = np.zeros((2, len(self.names) - 7, 6))
        self.history = np.zeros((4, 256, len(self.names)))
        self.stats = self.storage() if self.beta is None else None

    def __call__(self, i, t, d, lab, streams, heads, values):
        h, path, _ = d["index"]
        self.answer = self.observed[4 * self.new + i, h, path]
        super().__call__(i, t, d, lab, streams, heads, values)

    def observe(
        self,
        i,
        t,
        fold,
        views,
        a,
        p,
        y,
        w,
        h,
        ids,
        reps,
        inverse,
        current,
        first,
        refresh,
        u,
        v,
        sel,
    ):
        x = s.prev.actions(a, p, self.other)
        key = route(views[4], self.answer, current, refresh, reps, inverse)
        designs = list(s.transform(views))
        if self.beta is None:
            np.testing.assert_array_equal(key[reps][ids], key[current])
            self.collect(
                fold, [d[:, reps] for d in designs], key[reps], ids, x, y, w.sum(0) / 4
            )
            return
        z, weights = self.predict(fold, designs, key, current, first)
        err = float(abs(z - z[:, :, reps][:, :, inverse]).max())
        self.errors[-1] = max(self.errors[-1], err)
        assert err < 1e-7
        assert (weights >= 0).all()
        np.testing.assert_allclose(weights.sum(-1), 1, atol=1e-12, rtol=0)
        pred = np.einsum("lrnk,rnk->lrn", weights, x)
        assert ((pred >= -1e-12) & (pred <= 1 + 1e-12)).all()
        rest = np.stack(np.broadcast_arrays(*self.other, a, p))
        full = np.concatenate((pred, rest))
        self.measure(i, t, full, p, y, u, v, w, sel)
        inc = (full - p) * (2 * y - p - full)
        rows = np.einsum("urn,lrn->nl", w, inc) / (4 * 64)
        np.add.at(self.history[i], h, rows)
        for j in (0, 1):
            self.usage[j] += np.einsum(
                "rn,lrnk->lk", w.sum(0) * (refresh == j), weights
            )

    def select(self, table, fold):
        return table.mean(0) if self.new else table[fold]


def study_type(answer, locked):
    class Study(RoutedStudy):
        names = NAMES
        observed = answer

        def storage(self):
            return conditional.storage(len(s.VIEWS), 4), np.zeros((4, len(s.VIEWS), 4))

        def collect(self, *args):
            train(self.stats, *args)

        def predict(self, fold, designs, key, current, first):
            beta = self.select(self.beta, fold)
            seq = [
                decisions(designs, key, beta[:4], current, first),
                decisions(designs, key // 2, beta[4:], current, first),
                s.decisions(designs, self.select(locked, fold), current, first),
            ]
            return tuple(np.concatenate(part) for part in zip(*seq, strict=True))

    return Study


def verify(v, old, start, label):
    for axis in ("blocks", "guards"):
        diff = np.asarray(v[axis])[..., start:] - old[axis]
        err = float(abs(diff).max())
        assert err < 1e-12
        v["errors"][axis + label] = err


def threshold(v, prior, index):
    return max(
        prior["required"],
        max(prior["means"]),
        max(z for n, z in enumerate(v["means"]) if n != index),
    )


@torch.no_grad()
def report(root):
    observed = inputs()
    exact = json.loads(phase.precise.DEST.read_text())
    old = json.loads(phase.DEST.read_text())
    assert tuple(exact["originalNames"]) == s.NAMES
    locked = np.asarray(exact["beta"])
    diag = {}
    data, beta, parent = s.s.g.evaluate(
        root, study_type(observed, locked), fit=lambda z: fit(z, diag, locked)
    )
    assert len(diag["fit"]) == 4 * len(PARTS) * len(s.VIEWS)
    solved = max(d["gap"] for d in diag["fit"] + diag["sharedFit"]) <= 1e-6
    for key, v in data.items():
        verify(v, exact[key]["original"], len(ARMS), "R5593")
        v["required"] = threshold(v, old[key], RAW)
        v["pass"] = bool(
            solved and v["means"][RAW] > v["required"] and not v["harm"][RAW]
        )
    return dict(
        run=5598,
        registration=REG,
        source=phase.SOURCE,
        prior=conditional.b.LOCK,
        observed=conditional.INPUT,
        diagnosticHash=BOUND,
        actions=s.prev.ACTIONS,
        names=NAMES,
        primary=NAMES[RAW],
        penalty=s.PENALTY,
        tolerance=TOL,
        solved=solved,
        windows=parent["windows"],
        beta=beta.tolist(),
        partitions=PARTS,
        views=s.VIEWS,
        axes={
            "beta": "excluded panel, partition, view, feature, action",
            "histories": "panel history name",
            "phaseWeights": "initial or refresh, all but last seven names, action",
            "blocks": "panel environment schedule error family name",
            "guards": "environment schedule error window name",
        },
        **diag,
        **data,
        **{"pass": all(v["pass"] for v in data.values())},
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    torch.set_num_threads(1)
    doc = report(parser.parse_args().root)
    s.s.r.pool.prev.cache.write(DEST, doc)
    print(doc["solved"], doc["pass"])
