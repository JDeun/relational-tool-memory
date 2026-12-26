"""R5589. Separate when a revision is useful from how much it is used."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_confirmation_write_trust as s
import torch

REG = "f3b0d92dcbec8109d03c6e659d4a5a799bb6d9fd"
LOCK = "c082ea8703260da90ff42b1c86019ba3be54669a655811006c9967bde34b1350"
DEST = s.s.source.ROOT / "rtm-autoresearch-5589-confirmation-mean-match.json"
NAMES = (
    "hidden",
    "offPhase",
    "commonPhase",
    "phaseOnly",
    "offGlobal",
    "commonGlobal",
    "globalOnly",
    "off",
    "common",
    "anchor",
    "first",
)
OLD = (0, 7, 6)


def shift(x, w, target):
    if (
        x.shape != w.shape
        or x.ndim != 1
        or not ((x >= 0) & (x <= 1)).all()
        or not (w >= 0).all()
        or not np.isfinite(w).all()
        or not w.sum() > 0
        or not 0 <= target <= 1
    ):
        raise ValueError("Need probability rates and positive total mass")
    # The clipped mean is continuous and nondecreasing. No outcomes in the solve.
    lo, hi = -1.0, 1.0
    total = w.sum()
    for _ in range(54):
        mid = (lo + hi) / 2
        if np.dot(w, np.clip(x + mid, 0, 1)) < target * total:
            lo = mid
        else:
            hi = mid
    offset = (lo + hi) / 2
    err = abs(float(np.dot(w, np.clip(x + offset, 0, 1)) / total) - target)
    if err >= 1e-12:
        raise ValueError("Mean not matched")
    return offset


def match(x, w):
    if x.shape != (3, len(w)):
        raise ValueError("Three arms required")
    target = float(np.average(x[0], weights=w))
    return np.array([target, shift(x[1], w, target), shift(x[2], w, target)])


def calibrate(traces):
    by_phase = []
    for level in (0, 1):
        part = [
            (r[:, :, stage == level].reshape(3, -1), w[:, stage == level].reshape(-1))
            for r, w, stage in traces
        ]
        x = np.concatenate([a for a, _ in part], axis=1)
        w = np.concatenate([b for _, b in part])
        by_phase.append((x, w))
    both = (
        np.concatenate([x for x, _ in by_phase], axis=1),
        np.concatenate([w for _, w in by_phase]),
    )
    return np.stack([match(x, w) for x, w in (*by_phase, both)])


def apply(rates, phase, params):
    if (
        rates.shape[0] != 3
        or phase.shape != rates.shape[-1:]
        or params.shape != (3, 3)
        or phase.dtype != np.bool_
    ):
        raise ValueError("Need aligned phases and offsets")

    def control(b):
        target, d, e = b
        return (
            np.clip(rates[1] + d, 0, 1),
            np.clip(rates[2] + e, 0, 1),
            np.broadcast_to(target, rates[0].shape),
        )

    return np.stack(
        [
            rates[0],
            *control(params[phase.astype(int)].T),
            *control(params[2]),
            rates[1],
            rates[2],
        ]
    )


def comparisons(blocks, guards):
    if blocks.shape != (4, 2, 2, 2, 4, len(NAMES)) or guards.shape != (
        2,
        2,
        2,
        6,
        len(NAMES),
    ):
        raise ValueError("Unexpected panel layout")
    family = blocks.mean((0, 1, 2, 3))
    leave = (family.sum(0) - family) / 3
    avg = family.mean(0)
    paired = guards[..., 1:, :1] - guards[..., 1:, :]
    return {
        "family": family.tolist(),
        "excluding": leave.tolist(),
        "worseThan": (paired < -1e-12).sum((0, 1, 2, 3)).tolist(),
        "selection": bool(
            (avg[0] > avg[1:4]).all() and (leave[:, :1] > leave[:, 1:4]).all()
        ),
    }


class Study(s.Study):
    def __init__(self, *args):
        super().__init__(*args)
        self.rows = []

    def score(self, i, t, full, rates, h, refresh, p, y, u, v, w, sel):
        super().score(i, t, full, rates, h, refresh, p, y, u, v, w, sel)
        self.rows.append(
            (
                i,
                t,
                rates[list(OLD)],
                h,
                refresh,
                full[-2].copy(),
                p,
                y,
                w,
                sel.astype(bool),
            )
        )

    def finish(self, labs, ref):
        replay = super().finish(labs, ref)
        assert len(self.rows) == 40
        params = calibrate(
            [(r, w.sum(0), stage) for _, _, r, _, stage, _, _, _, w, _ in self.rows]
        )
        self.out = np.zeros((*self.out.shape[:-1], len(NAMES)))
        n = len(NAMES) - 2
        info = np.zeros((4, 256, 2, 1 + 2 * n))
        parts = np.zeros((4, 3))
        for i, t, r, h, stage, a, p, y, w, sel in self.rows:
            rates = apply(r, stage, params)
            pred = a + rates * (p - a)
            full = np.concatenate((pred, np.stack([a, np.broadcast_to(p, a.shape)])))
            self.measure(i, t, full, p, y, None, None, w, sel)
            gain = (pred - a) * (2 * y - a - pred)
            # Secondary attribution, with a phase-constant reference.
            dx = (rates[:4] - rates[3]) * (p - a)
            quad = np.stack(
                (2 * dx * (y - pred[3]), dx**2, rates[:4] * (p - a) ** 2), axis=1
            )
            parts += np.einsum("urn,lkrn->lk", w, quad) / (4 * 64 * 1024)
            terms = np.concatenate((np.ones_like(rates[:1]), rates, gain))
            rows = np.einsum("urn,lrn->nl", w, terms) / (4 * 64)
            np.add.at(info[i], (h, stage.astype(int)), rows)
        self.rows.clear()
        v = s.g.Study.finish(self, labs, ref)
        del v["counts"], v["pass"]
        total = info.mean((0, 1))
        rates = total[:, 1 : n + 1] / total[:, :1]
        pooled = total[:, 1 : n + 1].sum(0) / total[:, 0].sum()
        err = max(
            abs(rates[:, 1:4] - rates[:, :1]).max(), abs(pooled[1:7] - pooled[0]).max()
        )
        assert err < 1e-12
        np.testing.assert_allclose(
            total[:, n + 1 :].sum(0),
            np.asarray(v["means"])[:n] - v["means"][-2],
            atol=1e-12,
            rtol=0,
        )
        np.testing.assert_allclose(
            parts[:, 0] - parts[:, 1],
            np.asarray(v["means"])[:4] - v["means"][3],
            atol=1e-12,
            rtol=0,
        )
        family = info.reshape(4, 2, 4, 32, 2, -1).mean((0, 1, 3))
        omit = family.sum(0) - family
        v["sensitivity"] = {
            "leaveRateResidual": (
                (omit[:, :, 2:5] - omit[:, :, 1:2]) / omit[:, :, :1]
            ).tolist(),
            "linearDispersionExposure": parts.tolist(),
        }
        v["errors"]["rate"] = float(err)
        v.update(comparisons(np.array(v["blocks"]), np.array(v["guards"])))
        v.update(
            histories=info.tolist(),
            rates=pooled.tolist(),
            phaseRates=rates.tolist(),
            calibration=params.tolist(),
            mass=total[:, 0].tolist(),
        )
        return v, replay


@torch.no_grad()
def report(root):
    assert s.s.source.sha(s.DEST) == LOCK and s.s.source.sha(s.timing.DEST) == s.LOCK
    old = json.loads(s.DEST.read_text())
    assert tuple(old["names"][k] for k in OLD) == (
        "clipped.hidden",
        "clipped.off",
        "clipped.common",
    )
    result, beta, parent = s.g.evaluate(root, Study, fit=s.solve)
    np.testing.assert_allclose(beta, old["beta"], rtol=0, atol=1e-12)
    out = {}
    for name, (v, replay) in result.items():
        prior = old[name]
        for key in ("blocks", "guards", "histories"):
            err = float(abs(np.array(replay[key]) - np.array(prior[key])).max())
            assert err < 1e-12
            v["errors"][key + "R5588"] = err
            if key != "histories":
                np.testing.assert_allclose(
                    np.array(v[key])[..., [0, 7, 8, -2, -1]],
                    np.array(prior[key])[..., [*OLD, -2, -1]],
                    atol=1e-12,
                    rtol=0,
                )
        np.testing.assert_allclose(
            np.array(v["phaseRates"])[:, 0],
            np.array(prior["conditional"])[:, 0],
            rtol=0,
            atol=1e-12,
        )
        v["required"] = prior["required"]
        v["pass"] = bool(
            v["selection"] and not v["harm"][0] and v["means"][0] > prior["required"]
        )
        out[name] = v
    return {
        "run": 5589,
        "registration": REG,
        "source": LOCK,
        "names": NAMES,
        "diagnosticOnly": NAMES[1:7],
        "windows": parent["windows"],
        "axes": {
            "calibration": "initial refresh pooled x target offShift commonShift",
            "family": "family name",
            "excluding": "omittedFamily name, fixed full-sample calibration",
            "worseThan": "count of protected windows where hidden loses to each name",
            "histories": "panel history phase [mass rates gains vs anchor]",
            "blocks": "panel environment schedule error family name",
            "guards": "environment schedule error window name",
        },
        "selection": all(v["selection"] for v in out.values()),
        "pass": all(v["pass"] for v in out.values()),
        **out,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    torch.set_num_threads(1)
    doc = report(p.parse_args().root)
    s.r.pool.prev.cache.write(DEST, doc)
    print(doc["selection"], doc["pass"])
