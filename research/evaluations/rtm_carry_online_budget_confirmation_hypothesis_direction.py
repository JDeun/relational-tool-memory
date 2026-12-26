"""R5592. Remove hypothesis selection direction at fixed mass and phase means."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_confirmation_hypothesis_trust as s
import torch

REG = "543acf18706bf39d3892d921e8b7f1aaed852b9f"
LOCK = "d23b64dcfeae5856361822ce4b07699772f042e0db4b828c29de21e7c5b09b6f"
DEST = (
    s.prev.source.ROOT / "rtm-autoresearch-5592-confirmation-hypothesis-direction.json"
)
INDEX = (0, 2, 5)
ARMS = tuple(s.VIEWS[j] for j in INDEX)
NAMES = (
    *(a + "." + k for a in ARMS for k in ("full", "mass", "phase")),
    "anchor",
    "first",
)


def split(view, beta):
    # The first coordinate is the intercept, followed by both signs of six common inputs.
    phi = s.policy.basis(view)
    baseline = phi[..., :13] @ beta[:13]
    extra = phi[..., 13:] @ beta[13:]
    np.testing.assert_allclose(
        baseline + extra, s.policy.mix(phi, beta), atol=1e-12, rtol=0
    )
    return baseline, extra


def phase_totals(base, extra, stage, weights):
    if (
        base.shape != extra.shape
        or base.shape[1:3] != weights.shape
        or stage.shape != weights.shape[1:]
        or stage.dtype != np.bool_
        or not (weights >= 0).all()
    ):
        raise ValueError("Invalid phase layout")
    return np.einsum(
        "prn,clrnq->pclq",
        np.stack((weights * (~stage), weights * stage)),
        np.stack([base, extra]),
    )


def normalize(totals):
    primary, extra = totals.transpose(1, 0, 2, 3)
    full = primary + extra
    mass = extra.sum(-1, keepdims=True)
    denom = full.sum(-1, keepdims=True)
    if not (denom > 0).all():
        raise ValueError("Empty phase")
    return (
        full / denom,
        np.divide(extra, mass, out=np.zeros_like(extra), where=mass > 0),
        mass / denom,
    )


def projected(base, extra, stage, mean, direction):
    v = direction[stage.astype(int)].transpose(1, 0, 2)[:, None]
    p = mean[stage.astype(int)].transpose(1, 0, 2)[:, None]
    mu = extra.sum(-1, keepdims=True)
    shifted = base + mu * v
    pi = base + extra
    out = np.stack([pi, shifted, np.broadcast_to(p, base.shape)], axis=1)
    if (out < 0).any():
        raise ValueError("Negative weight")
    np.testing.assert_allclose(out.sum(-1), 1, atol=1e-12, rtol=0)
    np.testing.assert_allclose((shifted - base).sum(-1), mu[..., 0], atol=1e-12, rtol=0)
    return out.reshape(-1, *pi.shape[1:])


def summarize(v):
    fam = np.array(v["blocks"]).mean((0, 1, 2, 3))
    leave = (fam.sum(0) - fam) / 3
    sub = leave[:, :9].reshape(4, 3, 3)
    means = np.asarray(v["means"])[:9].reshape(3, 3)
    stable = (means[:, :1] > means[:, 1:]).all(1) & (sub[:, :, :1] > sub[:, :, 1:]).all(
        (0, 2)
    )
    guards = np.array(v["guards"])[..., 1:, :9].reshape(40, 3, 3)
    return {
        "family": fam.tolist(),
        "excluding": leave.tolist(),
        "stable": stable.tolist(),
        "worse": (guards[:, :, :1] < guards[:, :, 1:] - 1e-12).sum(0).tolist(),
    }


class Study(s.Study):
    def __init__(self, *args):
        super().__init__(*args)
        self.rows = []
        self.totals = np.zeros((2, 2, 3, 6))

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
        if self.beta is None:
            return
        beta = self.beta.mean(0) if self.new else self.beta[fold]
        base, extra = np.stack([split(views[n], beta[n]) for n in INDEX], axis=1)
        self.totals += phase_totals(
            base[:, :, current], extra[:, :, current], refresh, w.sum(0)
        )
        self.rows.append(
            (
                i,
                t,
                base,
                extra,
                current,
                refresh,
                h,
                w,
                a,
                p,
                self.other,
                y,
                sel.astype(bool),
            )
        )

    def finish(self, labs, ref):
        replay = super().finish(labs, ref)
        assert len(self.rows) == 40
        mean, direction, frac = normalize(self.totals)
        np.testing.assert_allclose(
            mean, np.array(replay["phaseWeights"])[:, list(INDEX)], rtol=0, atol=1e-12
        )
        self.out = np.zeros((*self.out.shape[:-1], len(NAMES)))
        usage = np.zeros((4, 2, 9, 6))
        hist = np.zeros((4, 256, len(NAMES)))
        for i, t, base, extra, current, stage, h, w, a, p, other, y, sel in self.rows:
            weights = projected(
                base[:, :, current], extra[:, :, current], stage, mean, direction
            )
            x = s.prev.actions(a, p, other)
            pred = np.einsum("lrnk,rnk->lrn", weights, x)
            full = np.concatenate((pred, np.stack([a, np.broadcast_to(p, a.shape)])))
            self.measure(i, t, full, p, y, None, None, w, sel)
            inc = (full - p) * (2 * y - p - full)
            np.add.at(hist[i], h, np.einsum("urn,lrn->nl", w, inc) / (4 * 64))
            sid = 2 * ((h // 32) % 4) + stage.astype(int)
            rows = np.einsum("rn,lrnk->nlk", w.sum(0), weights)
            np.add.at(usage.reshape(8, 9, 6), sid, rows)
        self.rows.clear()
        v = s.s.g.Study.finish(self, labs, ref)
        del v["counts"], v["pass"]
        total = usage.sum(0)
        actual = total / total.sum(-1, keepdims=True)
        err = float(abs(actual - mean.repeat(3, axis=1)).max())
        assert err < 1e-12
        v["errors"]["meansMatched"] = err
        omitted = total - usage
        omitted = (omitted / omitted.sum(-1, keepdims=True)).reshape(4, 2, 3, 3, 6)
        residual = omitted[:, :, :, 1:] - omitted[:, :, :, :1]
        np.testing.assert_allclose(hist.mean((0, 1)), v["means"], atol=1e-12, rtol=0)
        for key in ("blocks", "guards"):
            e = float(
                abs(
                    np.asarray(v[key])[..., [0, 3, 6, -2, -1]]
                    - np.asarray(replay[key])[..., [*INDEX, -2, -1]]
                ).max()
            )
            assert e < 1e-12
            v["errors"][key + "Full"] = e
        v.update(summarize(v))
        v.update(
            histories=hist.tolist(),
            mean=mean.tolist(),
            direction=direction.tolist(),
            mass=frac[..., 0].tolist(),
            exclusionResidual=residual.tolist(),
        )
        return v, replay


def assess(v):
    values = v["means"]
    return bool(values[0] > v["required"] and v["harm"][0] == 0 and v["stable"][0])


@torch.no_grad()
def run(root, tol):
    assert (
        s.prev.source.sha(s.DEST) == LOCK
        and s.prev.source.sha(s.prev.DEST) == s.SOURCE
        and s.prev.source.sha(s.s.DEST) == s.PARENT
    )
    assert s.prev.source.sha(s.prev.score.DEST) == s.prev.REFERENCE
    direct = json.loads(s.prev.score.DEST.read_text())
    assert direct["files"] == [
        s.prev.source.sha(s.prev.score.onset.path(j)) for j in range(8)
    ]
    old = json.loads(s.DEST.read_text())
    assert tuple(old["names"]) == s.NAMES
    diag = []
    data, beta, parent = s.s.g.evaluate(
        root, Study, fit=lambda stats: s.fit(stats, diag, tol=tol)
    )
    assert len(diag) == 32
    output = {}
    for name, (v, replay) in data.items():
        prev = old[name]
        for key in ("blocks", "guards"):
            err = float(abs(np.array(replay[key]) - np.array(prev[key])).max())
            v["errors"][key + "R5591"] = err
            actual = np.array(replay[key])[..., -7:]
            target = np.array(direct[name][key])[..., [*s.prev.SLOTS, -2, -1]]
            np.testing.assert_allclose(actual, target, rtol=0, atol=1e-12)
        v["required"] = max(prev["required"], max(replay["means"][1:]))
        v["original"] = replay
        output[name] = v
    solved = max(v["gap"] for v in diag) <= tol
    return {
        "registration": REG,
        "source": LOCK,
        "names": NAMES,
        "arms": ARMS,
        "actions": s.prev.ACTIONS,
        "windows": parent["windows"],
        "diagnosticOnly": [k for i, k in enumerate(NAMES[:9]) if i % 3],
        "tolerance": tol,
        "solved": solved,
        "fit": diag,
        "beta": beta.tolist(),
        "axes": {
            "mean": "phase arm action",
            "direction": "phase arm action",
            "mass": "phase arm",
            "histories": "panel history name",
            "exclusionResidual": "excluded family phase arm (mass or phase) action",
            "worse": "arm x (mass or phase) guard count",
            "original": "same as R5591",
        },
        "selection": all(v["stable"][0] for v in output.values()),
        "pass": solved and all(assess(v) for v in output.values()),
        **output,
    }


def report(root):
    doc = run(root, 1e-6)
    old = json.loads(s.DEST.read_text())
    np.testing.assert_allclose(doc["beta"], old["beta"], atol=1e-12, rtol=0)
    assert doc["solved"] and old["solved"]
    for name in ("R5264", "R5473"):
        for key in ("blocks", "guards"):
            assert doc[name]["errors"][key + "R5591"] < 1e-12
        del doc[name]["original"]
    del doc["beta"]
    return {"run": 5592, **doc}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    torch.set_num_threads(1)
    doc = report(p.parse_args().root)
    s.s.r.pool.prev.cache.write(DEST, doc)
    print(doc["selection"], doc["pass"])
