"""R5553. Attribute a frozen trust gate's gain on observable timing reversals."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_confirmation_onset_trust as m
import torch

REG = "44093dbf183a892faffbde0203bb381757c49664"
r = m.r
source = m.source
DEST = source.ROOT / "rtm-autoresearch-5553-confirmation-attribution.json"
STRATA = ("oldOld", "oldFlat", "flatOld", "flatFlat")
METRICS = (
    "mass",
    "anchorRate",
    "firstRate",
    "mixtureRate",
    "absFirst",
    "absMixture",
    "fromFirst",
    "fromMixture",
    "vsAnchor",
    "vsDisabled",
    "vsCoefficients",
    "vsRestored",
    "vsFirst",
)


def classify(first, both, active):
    if not (
        first.shape == both.shape == active.shape
        and np.isfinite([first, both]).all()
        and ((active == 0) | (active == 1)).all()
    ):
        raise ValueError("Invalid observed prefix")
    return active.astype(int) * 4 + 2 * (first > 0) + (both > 0)


def contributions(pred, rates, y):
    x, mix, a, p = pred[[0, -3, -2, -1]]
    if rates.shape != (*x.shape, 3) or not (rates >= 0).all():
        raise ValueError("Invalid rates")
    np.testing.assert_allclose(rates.sum(-1), 1, atol=1e-12, rtol=0)
    d = rates[..., 1] * (p - a)
    e = rates[..., 2] * (mix - a)
    np.testing.assert_allclose(a + d + e, x, atol=1e-12, rtol=0)
    c1 = d * (2 * y - x - a)
    c2 = e * (2 * y - x - a)
    for c, z in ((c1, d), (c2, e)):
        np.testing.assert_allclose(c, z * (2 * (y - a) - z) - d * e, atol=1e-12, rtol=0)

    def delta(other):
        return (y - other) ** 2 - (y - x) ** 2

    np.testing.assert_allclose(c1 + c2, delta(a), atol=1e-12, rtol=0)
    return np.stack(
        [
            np.ones_like(x),
            *np.moveaxis(rates, -1, 0),
            abs(d),
            abs(e),
            c1,
            c2,
            delta(a),
            delta(pred[7]),
            delta(pred[2]),
            delta(pred[8]),
            delta(p),
        ],
        -1,
    )


def summaries(total):
    # Summed over refresh status. Keep zero support distinct from zero change.
    rows = total.sum(0)
    normalized = [(row / row[0]).tolist() if row[0] > 0 else None for row in rows]

    def contrast(i, j, k):
        if normalized[i] is None or normalized[j] is None:
            return None
        return normalized[i][k] - normalized[j][k]

    return {
        "perRequest": rows.tolist(),
        "conditional": normalized,
        "contrasts": {
            "mixtureRate": contrast(1, 0, 3),
            "fromMixture": contrast(1, 0, 7),
            "fromFirst": contrast(2, 3, 6),
        },
    }


class Study(m.Study):
    def __init__(self, *args):
        super().__init__(*args)
        self.strata = np.zeros((4, 2, 2, 8, 2, 4, len(METRICS)))

    def record(self, i, t, d, active, pred, rates, y, w, sel):
        h, b, k = d["index"]
        before, both = self.log[0, :, t][:, h, b, k]
        group = classify(before, both, active)
        part = contributions(pred, rates, y)
        weighted = np.einsum("urn,rnl->unl", w, part)
        ix = (h // 32) * 8 + group
        for u, arr in enumerate(weighted):
            # Match the order of the four family blocks in each environment.
            dest = self.strata[i, t, u].reshape(64, -1)
            for n, col in enumerate(arr.T):
                dest[:, n] += np.bincount(ix, weights=col, minlength=64)

    def summarize(self, labs, anchor, ref):
        report = super().finish(labs, anchor)
        for name in ("blocks", "guards", "rates", "guardRates"):
            np.testing.assert_allclose(report[name], ref[name], rtol=0, atol=1e-12)
        blocks = self.strata.reshape(4, 2, 2, 2, 4, 2, 4, -1).transpose(
            0, 3, 1, 2, 4, 5, 6, 7
        ) / (32 * 64)
        target = np.asarray(ref["blocks"])
        direct = target[..., 0, None] - target[..., [10, 7, 2, 8, 11]]
        reproduced = blocks.sum((-3, -2))
        difference = float(abs(reproduced[..., 8:] - direct).max())
        assert difference < 1e-12
        np.testing.assert_allclose(
            reproduced[..., 6] + reproduced[..., 7], direct[..., 0], rtol=0, atol=1e-12
        )
        total = blocks.mean((0, 1, 2, 3, 4))
        v = total.sum((0, 1))
        np.testing.assert_allclose(v[1:4] / v[0], ref["rates"], atol=1e-12, rtol=0)
        mass = v[0] * (4 * 256 * 64 * 2 * 2)
        np.testing.assert_allclose(mass, ref["rateMass"], rtol=1e-12, atol=1e-12)
        return {
            "blocks": blocks.tolist(),
            "byRefresh": total.tolist(),
            "error": difference,
            "mass": float(mass),
            "mean": v.tolist(),
            **summaries(total),
        }


@torch.no_grad()
def report(root):
    digest = source.sha(m.DEST)
    doc = json.loads(m.DEST.read_text())
    assert doc["registration"] == m.REG and tuple(doc["names"]) == m.NAMES
    assert doc["files"] == m.hashes() and doc["source"] == source.sha(m.score.DEST)
    assert source.sha(r.DEST) == m.g.LOCK and source.sha(r.base.DEST) == m.g.DIRECT
    anchor = json.loads(r.DEST.read_text())
    bd = np.asarray(json.loads(r.base.DEST.read_text())["beta"][1])[:, :, 2]
    br = np.asarray(anchor["beta"])[:, 5]
    fixed = (
        *r.hidden.weights(),
        torch.from_numpy(bd[:, -12:]),
        torch.from_numpy(br[:, :54]),
        np.asarray(doc["beta"]),
    )
    results = {}
    for new, name in enumerate(("R5264", "R5473")):
        with m.mix.history(4 * new) as z:
            test = Study(new, z, *fixed)
            labs, _ = r.pool.replay(new, root, source.ROOT, test)
            results[name] = test.summarize(labs, anchor[name], doc[name])
    assert source.sha(m.DEST) == digest
    return {
        "run": 5553,
        "registration": REG,
        "source": digest,
        "strata": STRATA,
        "metrics": METRICS,
        "axes": {
            "blocks": "panel environment schedule error family refresh stratum metric",
            "byRefresh": "refresh stratum metric",
            "conditional": "stratum metric",
            "perRequest": "stratum metric",
        },
        **results,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    torch.set_num_threads(1)
    r.pool.prev.cache.write(DEST, report(p.parse_args().root))
