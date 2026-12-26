"""R5523. Diagnose the assumed conditional mean interval without fitting a new rule."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_confirmation_directional as m
import torch

g, r = m.g, m.r
REG = "046995c763c1510d2fa0f1afa63bb81396b1c0d1"
LOCK = "b70e4f8035b2638ea7b4c935de7445afa48f33c6023c297a23b801b4d2e9c72b"
DEST = r.source.ROOT / "rtm-autoresearch-5523-confirmation-mean-audit.json"
NAMES = (*m.NAMES, "hiddenVsDisabled")
COLUMNS = ("observed", "long", "short", "lower", "upper", "sensitivity")
CEILINGS = ("safeLong", "safeShort", "safeBest", "freeLong", "freeShort", "freeBest")


def audit(x, c, y, u, v):
    delta = x - c

    def gain(s):
        return delta * (2 * s - x - c)

    a, b = gain(u), gain(v)
    return np.stack(
        (gain(y), a, b, np.minimum(a, b), np.maximum(a, b), 2 * abs(delta)), -1
    )


def ceilings(p, c, u, v):
    p, c, u, v = np.broadcast_arrays(p, c, u, v)
    low = np.minimum(u, v)
    high = np.maximum(u, v)
    near = np.clip(c, low, high)
    far = np.clip(2 * near - c, 0, 1)

    def bound(s):
        x = np.clip(s, np.minimum(c, far), np.maximum(c, far))
        free = (s - p) ** 2
        val = free - (s - x) ** 2
        np.testing.assert_allclose(val, (x - p) * (2 * s - p - x), atol=1e-14, rtol=0)
        return val, free

    a, b = bound(u)
    d, e = bound(v)
    if (np.maximum(a, d) > np.maximum(b, e) + 1e-14).any():
        raise ValueError("Constraint improved the upper bound")
    return np.stack((a, d, np.maximum(a, d), b, e, np.maximum(b, e)), -1)


def departures(table):
    observed, _, _, lo, hi, scale = np.moveaxis(table, -1, 0)
    below = np.maximum(lo - observed, 0)
    above = np.maximum(observed - hi, 0)
    if ((scale == 0) & (below + above > 1e-12)).any():
        raise ValueError("Zero sensitivity mismatch")
    radius = np.divide(below + above, scale, out=np.zeros_like(scale), where=scale > 0)
    return np.stack((below, above, radius), -1)


class Study(m.Study):
    def __init__(self, *args):
        super().__init__(*args)
        self.values = np.zeros((4, 2, 2, 8, len(NAMES), 6))
        self.limit = np.zeros((4, 2, 2, 8, 6))

    def measure(self, i, t, forecasts, p, y, u, v, w, sel):
        super().measure(i, t, forecasts, p, y, u, v, w, sel)
        c = forecasts[7]
        cap = ceilings(p, c, u, v)
        self.limit[i, t] += sel[:8] @ np.einsum("urn,rnd->und", w, cap)
        for j, name in enumerate(NAMES):
            x, ref = (
                (forecasts[0], forecasts[6])
                if name == "hiddenVsDisabled"
                else (forecasts[j], c)
            )
            metrics = audit(x, ref, y, u, v)
            if j < 11 and (metrics[..., 3] < -1e-14).any():
                raise ValueError("Expected nonnegative gains against reference")
            if j == 8:
                np.testing.assert_allclose(
                    metrics[..., 3], (x - c) ** 2, atol=1e-14, rtol=0
                )
            self.values[i, t, :, :, j] += sel[:8] @ np.einsum(
                "urn,rnd->und", w, metrics
            )

    def summarize(self, ref):
        self.check(False)
        blocks = self.values.reshape(4, 2, 2, 2, 4, len(NAMES), 6).transpose(
            0, 3, 1, 2, 4, 5, 6
        ) / (32 * 64)
        cap = self.limit.reshape(4, 2, 2, 2, 4, 6).transpose(0, 3, 1, 2, 4, 5) / (
            32 * 64
        )
        prior = np.asarray(ref["blocks"])
        desired = np.concatenate(
            (prior - prior[..., 7:8], prior[..., 0:1] - prior[..., 6:7]), axis=-1
        )
        err = float(abs(blocks[..., 0] - desired).max())
        assert err < 1e-12
        panels = blocks.mean((2, 3, 4))
        env = panels.mean(0)
        pooled = np.concatenate((env.mean(0, keepdims=True), env))
        top = cap.mean((0, 2, 3, 4))
        gaps = departures(panels)
        return {
            "blocks": blocks.tolist(),
            "bounds": cap.tolist(),
            "aggregate": pooled.tolist(),
            "ceilings": np.concatenate((top.mean(0, keepdims=True), top)).tolist(),
            "departures": departures(pooled).tolist(),
            "error": err,
            "panelCounts": (gaps[..., :2] > 1e-12).sum(0).tolist(),
        }


@torch.no_grad()
def report(root):
    assert r.source.sha(m.DEST) == LOCK
    doc = json.loads(m.DEST.read_text())
    assert tuple(doc["names"]) == m.NAMES and tuple(doc["views"]) == r.VIEWS
    assert r.source.sha(r.DEST) == doc["source"] == g.LOCK
    assert r.source.sha(r.base.DEST) == doc["direct"] == g.DIRECT
    data = json.loads(r.DEST.read_text())
    prior = json.loads(r.base.DEST.read_text())
    assert data["files"] == [r.source.sha(r.hidden.path(j)) for j in range(8)]
    bd = np.asarray(prior["beta"][1])[:, -12:, 2]
    br = np.asarray(data["beta"])[:, 5, :54]
    beta = np.asarray(doc["beta"])
    np.testing.assert_array_equal(beta.mean(0), doc["betaTransfer"])
    args = (*r.hidden.weights(), torch.from_numpy(bd), torch.from_numpy(br), beta)
    results = {}
    for new, name in enumerate(("R5264", "R5473")):
        path = r.source.ROOT / r.pool.fixed.transfer.INPUT if new else r.source.DEST
        assert r.source.sha(path) == r.hidden.LOCKS[new][0]
        with np.load(path) as z:
            test = Study(new, z, *args)
            r.pool.replay(new, root, r.source.ROOT, test)
            results[name] = test.summarize(doc[name])
    return {
        "run": 5523,
        "registration": REG,
        "source": LOCK,
        "names": NAMES,
        "metrics": COLUMNS,
        "limits": CEILINGS,
        "axes": {
            "blocks": "panel environment schedule error family name metric",
            "bounds": "panel environment schedule error family limit",
            "aggregate": "[pooled typical shifted] name metric",
            "departures": "[pooled typical shifted] name [below above radius]",
            "ceilings": "[pooled typical shifted] limit",
            "panelCounts": "environment name [below above]",
        },
        **results,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    torch.set_num_threads(1)
    result = report(parser.parse_args().root)
    r.pool.prev.cache.write(DEST, result)
