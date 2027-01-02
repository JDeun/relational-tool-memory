"""R5595. Unregularized, hindsight-only limits at fixed RTM action features."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_confirmation_training_phase as phase
import torch

s = phase.s
D = s.D
REG = "835a98b7a908a4bc2fc96d20755e9600e0f9ed45"
LOCK = "b5c0dfb40e8f31dbd07c6dec8e51e8852dbea11dc99cc36434053d07764b084c"
DEST = (
    s.prev.source.ROOT / "rtm-autoresearch-5595-confirmation-representation-bound.json"
)
INDEX = (0, 2, 4, 5, 6, 7)
NAMES = (*(s.VIEWS[i] for i in INDEX), "phase")


def value_gradient(h, q, x):
    z = x[:, 1:].ravel()
    hz = h @ z
    v = float(z @ (2 * q.ravel() - hz))
    grad = np.zeros_like(x)
    grad[:, 1:] = 2 * (q - hz.reshape(-1, 5))
    return v, grad


def certificate(h, q, x):
    if (x < 0).any() or not np.allclose(x.sum(1), 1, atol=1e-12, rtol=0):
        raise ValueError("Infeasible candidate")
    v, grad = value_gradient(h, q, x)
    return v, v + float(((grad.max(1, keepdims=True) - grad) * x).sum())


def bound(h, q, den, limit=8192):
    if (
        not np.isfinite(h).all()
        or not np.isfinite(q).all()
        or den <= 0
        or h.shape != (q.size, q.size)
        or q.shape[1] != 5
    ):
        raise ValueError("Invalid moments")
    live = np.flatnonzero(np.diag(h).reshape(-1, 5).any(1) | q.any(1))
    ids = (5 * live[:, None] + np.arange(5)).ravel()
    h = h[np.ix_(ids, ids)]
    h = (h + h.T) / 2
    q = q[live]
    step = 2 * float(abs(h).sum(1).max(initial=0))
    step = max(step, 1e-10)
    x = np.zeros((len(live), 6))
    x[:, 0] = 1
    z = x.copy()
    low, high = certificate(h, q, x)
    best = x.copy()
    dual = x.copy()
    it = 0
    while it < limit and high - low > 0.002 * den * 1e-6:
        it += 1
        _, grad = value_gradient(h, q, z)
        nxt = s.policy.project(z + grad / step)
        z = nxt + ((it - 1) / (it + 2)) * (nxt - x)
        x = nxt
        if it % 8 == 0 or it == limit:
            lower, upper = certificate(h, q, x)
            if lower > low:
                low, best = lower, x.copy()
            if upper < high:
                high, dual = upper, x.copy()
    assert high >= low - 1e-12
    return {
        "lower": low / den,
        "upper": high / den,
        "iterations": it,
        "active": live.tolist(),
        "primal": best.tolist(),
        "tangent": dual.tolist(),
    }


def containers():
    return [
        [(np.zeros((5 * D, 5 * D)), np.zeros((D, 5))) for _ in NAMES] for _ in range(4)
    ]


def stage_basis(stage):
    v = np.zeros((*stage.shape, D))
    v[..., 0] = 1 - stage
    v[..., 1] = stage
    return v


def certify(buffers, ref, stage, coef, new):
    anchors = np.array(ref["blocks"])[..., -2].mean((1, 2, 3, 4))
    means = np.array(ref["blocks"]).mean((1, 2, 3, 4))
    expected = np.column_stack(
        (means[:, list(INDEX)], np.array(stage["blocks"])[..., 8].mean((1, 2, 3, 4)))
    )
    errors = []
    shared = []
    separate = []
    for n in range(len(NAMES)):
        h = np.zeros_like(buffers[0][n][0])
        q = np.zeros_like(buffers[0][n][1])
        parts = []
        for fold in range(4):
            gram, rhs = buffers[fold][n]
            if n < len(INDEX):
                x = coef[fold, INDEX[n]]
            else:
                x = np.zeros((D, 6))
                x[:, 0] = 1
                x[:2] = coef[fold, -1, :2]
            actual = value_gradient(gram, rhs, x)[0] / (256 * 64) + anchors[fold]
            err = float(abs(actual - expected[fold, n]))
            assert err < 1e-12
            errors.append(err)
            h += gram
            q += rhs
            if not new:
                parts.append(bound(gram, rhs, 256 * 64))
        shared.append(bound(h, q, 1024 * 64))
        if not new:
            separate.append(parts)
        print("bounded", new, NAMES[n], flush=True)

    def limits(key):
        common = np.array([v[key] for v in shared]) + anchors.mean()
        actual = (
            common
            if new
            else np.array([[q[key] for q in seq] for seq in separate]).mean(1)
            + anchors.mean()
        )
        return common, actual

    limits_shared_lower, lower = limits("lower")
    shared_upper, upper = limits("upper")
    assert (upper >= limits_shared_lower - 1e-12).all() and (
        upper >= expected.mean(0) - 1e-12
    ).all()
    return {
        "shared": shared,
        "byPanel": separate,
        "sharedLower": limits_shared_lower.tolist(),
        "sharedUpper": shared_upper.tolist(),
        "lower": lower.tolist(),
        "upper": upper.tolist(),
        "reference": expected.mean(0).tolist(),
        "maxError": max(errors),
    }


class Study(s.Study):
    def __init__(self, *args):
        super().__init__(*args)
        self.bounds = None if self.beta is None else containers()
        self.stats = None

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
        # Frozen R5593 coefficients are supplied only for reproduction, never tuned here.
        if self.beta is None:
            return
        super().observe(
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
        )
        x = s.prev.actions(a, p, self.other)
        gram, b = s.prev.moments(x, y, w.sum(0) / 4, current)
        designs = list(s.transform(views))
        for n, k in enumerate(INDEX):
            s.policy.aggregate(self.bounds[i][n], designs[k], gram, b)
        s.policy.aggregate(self.bounds[i][-1], stage_basis(views[0][..., 5]), gram, b)

    def finish(self, labs, ref):
        return super().finish(labs, ref), self.bounds


@torch.no_grad()
def report(root):
    assert s.prev.source.sha(phase.DEST) == LOCK
    assert s.prev.source.sha(phase.precise.DEST) == phase.SOURCE
    assert s.prev.source.sha(s.prev.score.DEST) == s.prev.REFERENCE
    direct = json.loads(s.prev.score.DEST.read_text())
    assert direct["files"] == [
        s.prev.source.sha(s.prev.score.onset.path(j)) for j in range(8)
    ]
    old = json.loads(phase.precise.DEST.read_text())
    trial = json.loads(phase.DEST.read_text())
    assert old["solved"] and trial["solved"] and tuple(trial["names"]) == phase.NAMES
    locked = np.array(old["beta"])
    data, _, _ = s.s.g.evaluate(root, Study, fit=lambda _: locked)
    out = {}
    for new, k in enumerate(("R5264", "R5473")):
        replay, buffers = data.pop(k)
        for key in ("blocks", "guards"):
            np.testing.assert_allclose(
                replay[key], old[k]["original"][key], atol=1e-12, rtol=0
            )
        beta = (
            locked if not new else np.repeat(locked.mean(0, keepdims=True), 4, axis=0)
        )
        const = np.array(trial["tables"])[:, :, 8]
        if new:
            const = np.repeat(const.mean(0, keepdims=True), 4, axis=0)
        stage = np.zeros((4, 1, D, 6))
        stage[:, 0, :2] = const
        v = certify(
            buffers, replay, trial[k], np.concatenate((beta, stage), axis=1), new
        )
        del buffers
        v["required"] = trial[k]["required"]
        v["below"] = [a <= v["required"] for a in v["upper"]]
        v["above"] = [a > v["required"] for a in v["lower"]]
        out[k] = v
    return {
        "run": 5595,
        "registration": REG,
        "source": LOCK,
        "precision": phase.SOURCE,
        "names": NAMES,
        "diagnosticOnly": True,
        "actions": s.prev.ACTIONS,
        "axes": {
            "lower": "gain vs first, R5264 separate and R5473 shared",
            "shared": "by name, raw bounds measured vs anchor",
            "byPanel": "name panel, raw bounds measured vs anchor",
            "primal": "active feature by action at lower bound",
            "tangent": "active feature by action at upper bound",
        },
        **out,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    torch.set_num_threads(1)
    doc = report(p.parse_args().root)
    s.s.r.pool.prev.cache.write(DEST, doc)
    print([doc[k]["below"][0] for k in ("R5264", "R5473")])
