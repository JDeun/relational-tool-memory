"""R5591. Cross-fit a convex decision over four mechanisms and two baselines."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_confirmation_hypothesis_bound as prev
import torch

from research.runtime import rtm_hypothesis_trust as policy

s = prev.s
D = policy.DIM
REG = "46c4735e3b4270e95e4896256f10b97f070311b0"
SOURCE = "b89de9773dc9d8db82de2987ed74435350007cb4434020e70fd7ad16a559f82f"
PARENT = "c082ea8703260da90ff42b1c86019ba3be54669a655811006c9967bde34b1350"
DEST = prev.source.ROOT / "rtm-autoresearch-5591-confirmation-hypothesis-trust.json"
VIEWS = (*s.policy.VIEWS, "constant")
ARMS = (*VIEWS, "off", "noRefresh")
NAMES = (*ARMS, *prev.ACTIONS[2:], "allFour", "anchor", "first")
PENALTY = s.r.base.PENALTY
CHECK = np.random.default_rng(5591).dirichlet(np.ones(6), D)


def buffers():
    def one():
        return np.zeros((5 * D, 5 * D)), np.zeros((D, 5))

    return [[one() for _ in VIEWS] for _ in range(4)], np.zeros((4, len(VIEWS)))


def fit(stats, diagnostics, *, tol=1e-6):
    pairs, loss = stats
    out = np.zeros((4, len(VIEWS), D, 6))
    out[..., 0] = 1
    for fold, seq in enumerate(pairs):
        for n, (h, q) in enumerate(seq):
            vec = CHECK[:, 1:].ravel()
            err = abs(float(vec @ h @ vec - 2 * q.ravel() @ vec - loss[fold, n]))
            assert err < 1e-10
            live = np.flatnonzero(np.diag(h).reshape(D, 5).any(1) | q.any(1))
            col = (5 * live[:, None] + np.arange(5)).ravel()
            assert len(live) > 0
            coeff, gap, it = policy.solve(
                h[np.ix_(col, col)], q[live], PENALTY, tol=tol
            )
            out[fold, n, live] = coeff
            diagnostics.append(
                {
                    "fold": fold,
                    "view": VIEWS[n],
                    "gap": gap,
                    "iterations": it,
                    "active": len(live),
                    "momentError": err,
                }
            )
        print("solve", fold, max(d["gap"] for d in diagnostics), flush=True)
    return out


def transform(views):
    for view in views:
        yield policy.basis(view)
    x = np.zeros((*views[0].shape[:-1], D))
    x[..., 0] = 1
    yield x


def decisions(designs, beta, current, first):
    z = [policy.mix(f, b) for f, b in zip(designs, beta, strict=True)]
    z.append(policy.mix(designs[VIEWS.index("common")], beta[0]))
    weights = np.stack(z)
    return weights, np.concatenate(
        (weights[:, :, current, :], weights[:1, :, first, :]), axis=0
    )


def train(stats, fold, designs, reps, ids, x, a, y, w):
    pairs, loss = stats
    weight = w.sum(0) / 4
    gram, rhs = prev.moments(x, y, weight, ids)
    for n, features in enumerate(designs):
        phi = features[:, reps]
        policy.aggregate(pairs[fold][n], phi, gram, rhs)
        # Check an independent interior decision against the original per-request loss.
        pred = np.einsum("rnk,rnk->rn", x, (phi @ CHECK)[:, ids])
        loss[fold, n] += np.sum(weight * (pred - a) * (pred + a - 2 * y))


class Study(s.Study):
    def __init__(self, *args):
        super().__init__(*args)
        self.out = np.zeros((*self.out.shape[:-1], len(NAMES)))
        self.stats = buffers() if self.beta is None else None
        self.usage = np.zeros((2, len(ARMS), 6))
        self.history = np.zeros((4, 256, len(NAMES)))

    def __call__(self, i, t, d, lab, streams, heads, values):
        if not t:
            self.data = prev.score.read(i + 4 * self.new)
        self.other = prev.alternatives(self.data, values, t, d)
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
        x = prev.actions(a, p, self.other)
        designs = list(transform(views))
        if self.beta is None:
            train(self.stats, fold, designs, reps, ids, x, a, y, w)
            return
        beta = self.beta.mean(0) if self.new else self.beta[fold]
        z, weights = decisions(designs, beta, current, first)
        err = float(abs(z - z[:, :, reps, :][:, :, inverse, :]).max())
        self.errors[-1] = max(self.errors[-1], err)
        assert err < 1e-7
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

    def finish(self, labs, ref):
        v = s.g.Study.finish(self, labs, ref)
        del v["counts"]
        fam = np.array(v["blocks"]).mean((0, 1, 2, 3))
        np.testing.assert_allclose(
            self.history.reshape(4, 2, 4, 32, -1).mean((0, 1, 3)),
            fam,
            atol=1e-12,
            rtol=0,
        )
        den = self.usage.sum(-1, keepdims=True)
        assert (den > 0).all()
        np.testing.assert_allclose(
            den, np.broadcast_to(den[:, :1], den.shape), atol=1e-10, rtol=1e-12
        )
        v.update(
            histories=self.history.tolist(),
            family=fam.tolist(),
            excluding=((fam.sum(0) - fam) / 3).tolist(),
            phaseWeights=(self.usage / den).tolist(),
            phaseMass=(den[:, 0, 0] / (4 * 64 * 1024)).tolist(),
            prefixErrors=self.errors.tolist(),
        )
        return v


@torch.no_grad()
def report(root):
    assert prev.source.sha(prev.DEST) == SOURCE and prev.source.sha(s.DEST) == PARENT
    assert prev.source.sha(prev.score.DEST) == prev.REFERENCE
    direct = json.loads(prev.score.DEST.read_text())
    assert direct["files"] == [
        prev.source.sha(prev.score.onset.path(j)) for j in range(8)
    ]
    old = json.loads(s.DEST.read_text())
    diag = []
    data, beta, parent = s.g.evaluate(root, Study, fit=lambda z: fit(z, diag))
    assert len(diag) == 4 * len(VIEWS)
    solved = max(q["gap"] for q in diag) <= 1e-6
    for key, v in data.items():
        for label in ("blocks", "guards"):
            actual = np.array(v[label])[..., -7:]
            target = np.array(direct[key][label])[..., [*prev.SLOTS, -2, -1]]
            err = float(abs(actual - target).max())
            assert err < 1e-12
            v["errors"][label + "R5535"] = err
        np.testing.assert_allclose(v["phaseMass"], old[key]["mass"], atol=1e-12, rtol=0)
        means = v["means"]
        v["required"] = max(old[key]["required"], max(means[1:]))
        v["prediction"] = [
            means[0] > old[key]["means"][0],
            means[0] > max(means[k] for k in (4, 5, 8)),
        ]
        v["pass"] = bool(solved and means[0] > v["required"] and not v["harm"][0])
    return {
        "run": 5591,
        "registration": REG,
        "source": SOURCE,
        "parent": PARENT,
        "reference": prev.REFERENCE,
        "names": NAMES,
        "actions": prev.ACTIONS,
        "views": VIEWS,
        "windows": parent["windows"],
        "penalty": PENALTY,
        "fit": diag,
        "solved": solved,
        "beta": beta.tolist(),
        "axes": {
            "histories": "panel history name",
            "phaseWeights": "initial or refresh, first 10 names, action",
            "family": "family name",
            "beta": "excluded panel, view, feature, action",
            "prefixErrors": "by view then mixture weight",
            "blocks": "panel environment schedule error family name",
            "guards": "environment schedule error window name",
        },
        "pass": all(v["pass"] for v in data.values()),
        **data,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    torch.set_num_threads(1)
    doc = report(p.parse_args().root)
    s.r.pool.prev.cache.write(DEST, doc)
    print(doc["solved"], doc["pass"])
