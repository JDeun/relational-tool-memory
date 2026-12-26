"""R5596-97. Upper bounds with phase-specific magnitude and observed-answer tables."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_confirmation_representation_bound as b
import torch

REG = "7ebc44a3d97b64f1ff1485f7ad46e00e37ed2b0e"
LOCK = "38b0e28549033db47fce7d40e3685c1a18e73046e951254b690e336bf9050797"
INPUT = "674271b7e11ee30f24e42ac44a402cffe77acb4b24af50fb134d545331c3541b"
s = b.s
source = s.prev.source
DEST = source.ROOT / "rtm-autoresearch-5597-confirmation-conditional-bound.json"
MASS = source.ROOT / "rtm-autoresearch-5596-confirmation-magnitude-bound.json"
INDEX = (*b.phase.INDEX, 6, 7)
NAMES = tuple(s.VIEWS[k] for k in INDEX)


def compressed(phi, phase):
    if phi.shape[:-1] != phase.shape or phi.shape[-1] != s.D or phase.dtype != np.bool_:
        raise ValueError("Need observed phases")
    z = np.zeros_like(phi)
    z[..., :13] = phi[..., :13]
    mass = phi[..., 13:].sum(-1)
    z[..., 13] = mass * (~phase)
    z[..., 14] = mass * phase
    np.testing.assert_allclose(z.sum(-1), 1, atol=1e-12, rtol=0)
    return z


def codes(raw, answer):
    # The raw arm prepends seven common coordinates to the aligned two records.
    stage = raw[..., 5]
    if not np.isin(stage, (0, 1)).all() or not np.isin(answer, (0, 1)).all():
        raise ValueError("No stage or no check")
    bit = raw[..., 7 + 8 + 1] > 0
    np.testing.assert_array_equal(bit, np.broadcast_to(answer, bit.shape))
    np.testing.assert_array_equal(stage, np.broadcast_to(stage[:1], stage.shape))
    return 2 * stage.astype(int) + bit


def storage(n, m):
    return [
        [
            [(np.zeros((s.D * 5, s.D * 5)), np.zeros((s.D, 5))) for _ in range(m)]
            for _ in range(n)
        ]
        for _ in range(4)
    ]


def merged(seq):
    h, q = (x.copy() for x in seq[0])
    for a, c in seq[1:]:
        h += a
        q += c
    return h, q


def combine(groups, anchor, den):
    rows = [b.bound(*merged(seq), den) for seq in groups]
    return {
        "lower": anchor + sum(x["lower"] for x in rows),
        "upper": anchor + sum(x["upper"] for x in rows),
        "cells": rows,
    }


def check_tables(buffers, old, coeff, ref, anchors, new, level):
    n = len(buffers[0])
    parts = []
    low = []
    high = []
    error = 0.0
    for j in range(n):
        panel = []
        for i in range(4):
            g = buffers[i][j]
            values = [b.value_gradient(h, q, coeff[i, j])[0] for h, q in g]
            err = abs(sum(values) / (256 * 64) + anchors[i] - ref[i, j])
            error = max(error, float(err))
            assert err < 1e-12
            if level == 2:
                g = [merged(g[:2]), merged(g[2:])]
            if len(g) != level:
                raise ValueError("Incorrect partition")
            panel.append(g)
        fold_groups = [panel] if new else [[row] for row in panel]
        per = []
        for i, panels in enumerate(fold_groups):
            base = anchors.mean() if new else anchors[i]
            per.append(
                combine(list(zip(*panels, strict=True)), base, len(panels) * 256 * 64)
            )
        parts.append(per)
        low.append(float(np.mean([a["lower"] for a in per])))
        high.append(float(np.mean([a["upper"] for a in per])))
        print("bounded", new, level, NAMES[j], flush=True)
    high = np.array(high)
    assert (high >= ref.mean(0) - 1e-12).all()
    required = old["required"]
    return {
        "names": NAMES[:n],
        "partitions": parts,
        "reference": ref.mean(0).tolist(),
        "lower": low,
        "upper": high.tolist(),
        "below": (high <= required).tolist(),
        "above": (np.asarray(low) > required).tolist(),
        "required": required,
        "maxError": error,
    }


def study_type(observed):
    class Study(s.Study):
        def __init__(self, *args):
            super().__init__(*args)
            self.stats = None
            if self.beta is not None:
                self.mass = storage(4, 1)
                self.cells = storage(6, 4)

        def __call__(self, i, t, d, lab, streams, heads, values):
            if self.beta is not None:
                h, path, _ = d["index"]
                self.answer = observed[4 * self.new + i, h, path]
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
            slots = np.full(views[0].shape[1], -1, dtype=int)
            slots[current] = self.answer
            np.testing.assert_array_equal(slots[current], self.answer)
            key = codes(views[4], slots)
            np.testing.assert_array_equal(key[0, current] // 2, refresh)
            x = s.prev.actions(a, p, self.other)
            g, q = s.prev.moments(x, y, w.sum(0) / 4, current)
            designs = list(s.transform(views))
            for j, n in enumerate(INDEX):
                phi = designs[n]
                if j < 4:
                    s.policy.aggregate(
                        self.mass[i][j][0], compressed(phi, key >= 2), g, q
                    )
                for r in range(4):
                    mask = (key == r).ravel()
                    if mask.any():
                        s.policy.aggregate(
                            self.cells[i][j][r],
                            phi.reshape(-1, s.D)[mask],
                            g[mask],
                            q[mask],
                        )

        def finish(self, labs, ref):
            return super().finish(labs, ref), self.mass, self.cells

    return Study


def generality(old, mass, stage, cond):
    # A separate intercept per stage is exactly R5595's phase basis.
    assert stage["upper"][-1] >= old["lower"][-1] - 1e-12
    assert old["upper"][-1] >= stage["lower"][-1] - 1e-12
    above = np.array(stage["upper"])
    assert (above[:4] >= np.array(mass["lower"]) - 1e-12).all()
    assert (
        above >= np.array(old["lower"])[[b.NAMES.index(k) for k in NAMES]] - 1e-12
    ).all()
    assert (np.array(cond["upper"]) >= np.array(stage["lower"]) - 1e-12).all()


@torch.no_grad()
def report(root):
    path = source.ROOT / "rtm-autoresearch-5583-confirmation-temporal-input.npz"
    assert source.sha(b.DEST) == LOCK and source.sha(path) == INPUT
    assert (
        source.sha(b.phase.DEST) == b.LOCK
        and source.sha(b.phase.precise.DEST) == b.phase.SOURCE
    )
    assert source.sha(s.prev.score.DEST) == s.prev.REFERENCE
    direct = json.loads(s.prev.score.DEST.read_text())
    assert direct["files"] == [source.sha(s.prev.score.onset.path(j)) for j in range(8)]
    prev = json.loads(b.DEST.read_text())
    exact = json.loads(b.phase.precise.DEST.read_text())
    trial = json.loads(b.phase.DEST.read_text())
    assert (
        tuple(trial["names"]) == b.phase.NAMES
        and tuple(exact["originalNames"]) == s.NAMES
    )
    with np.load(path) as f:
        observed = f["observed"]
    beta = np.asarray(exact["beta"])
    tables = np.array(trial["tables"])[:, :, :4].transpose(0, 2, 1, 3)
    data, _, _ = s.s.g.evaluate(root, study_type(observed), fit=lambda _: beta)
    small = {}
    wide = {}
    for new, k in enumerate(("R5264", "R5473")):
        replay, mass, cells = data.pop(k)
        for label in ("blocks", "guards"):
            np.testing.assert_allclose(
                replay[label], exact[k]["original"][label], atol=1e-12, rtol=0
            )

        def actual(z, new=new):
            return np.repeat(z.mean(0, keepdims=True), 4, 0) if new else z

        co = actual(beta[:, list(INDEX)])
        reduced = np.zeros_like(co[:, :4])
        reduced[:, :, :13] = co[:, :4, :13]
        reduced[:, :, 13:15] = actual(tables)
        reduced[:, :, 15:, 0] = 1
        blocks = np.array(replay["blocks"]).mean((1, 2, 3, 4))
        anchors = blocks[:, -2]
        ref = np.array(trial[k]["blocks"]).mean((1, 2, 3, 4))[:, :4]
        small[k] = check_tables(mass, prev[k], reduced, ref, anchors, new, 1)
        control = blocks[:, list(INDEX)]
        stage = check_tables(cells, prev[k], co, control, anchors, new, 2)
        both = check_tables(cells, prev[k], co, control, anchors, new, 4)
        generality(prev[k], small[k], stage, both)
        wide[k] = {"stage": stage, "stageAnswer": both}
        del mass, cells
    meta = {
        "registration": REG,
        "source": LOCK,
        "observed": INPUT,
        "diagnosticOnly": True,
        "actions": s.prev.ACTIONS,
        "axes": {
            "partitions": "arm x panel (transfer pooled)",
            "cells": "one entry per table, gain above anchor normalized to full panel",
            "lower": "average gain vs first",
            "upper": "average upper bound vs first",
        },
    }
    return {"run": 5596, **meta, **small}, {"run": 5597, **meta, **wide}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    torch.set_num_threads(1)
    small, wide = report(p.parse_args().root)
    s.s.r.pool.prev.cache.write(MASS, small)
    s.s.r.pool.prev.cache.write(DEST, wide)
    print([wide[k]["stageAnswer"]["below"][0] for k in ("R5264", "R5473")])
