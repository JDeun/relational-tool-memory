"""R1052. Empirical ceilings on common evidence gates and hindsight switch schedules."""

import json

import numpy as np
import rtm_age_evidence as evidence
import rtm_monotone_limit as iso
import torch

b, root = evidence.b, evidence.root
SOURCE = "47395a7add90bd4e21e99a854f0340e52ed9f5804d72655b263a4a6b8690a6b0"


def timing(g):
    sums = np.concatenate((np.zeros_like(g[..., :1]), g.cumsum(-1)), axis=-1)
    smallest = np.minimum.accumulate(sums, axis=-1)
    return np.stack(
        [
            sums[..., -1] - smallest[..., -1],
            (sums - smallest).max(-1),
            np.maximum(g, 0).sum(-1),
        ],
        axis=-1,
    )


def check():
    iso.check()
    rng = np.random.default_rng(105201)
    for n in range(1, 17):
        g = rng.normal(size=(16, n))
        g[0] = 0
        g[1] = -np.abs(g[1])
        g[2] = np.abs(g[2])
        best = np.stack(
            [
                np.max([g[:, i:].sum(1) for i in range(n + 1)], 0),
                np.max(
                    [g[:, i:j].sum(1) for i in range(n + 1) for j in range(i, n + 1)], 0
                ),
                np.where(g > 0, g, 0).sum(1),
            ],
            -1,
        )
        np.testing.assert_allclose(timing(g), best, atol=1e-12, rtol=0)


def bound(log, y, low, high, losses):
    assert log.shape == y.shape == low.shape == high.shape and log.shape[-1] == 64
    assert np.isfinite(log).all()
    best = min(losses, key=losses.get)
    ref = losses[best]
    a, b = (low - y) ** 2, (high - y) ** 2
    assert (
        abs(a.mean() - losses["low_learned"]) < 1e-12
        and abs(b.mean() - losses["age_both"]) < 1e-12
    )

    def row(loss, gap=0.0):
        ceiling = float(ref - loss + gap + 1e-12)
        return {
            "hindsightBrier": float(loss),
            "certificateGap": gap,
            "gainUpper": ceiling,
            "below": ceiling < 0.0005,
        }

    gains = timing(a - b).reshape(-1, 3).mean(0) / 64
    assert (np.diff(gains) >= -1e-12).all()
    out = {
        k: row(a.mean() - v)
        for k, v in zip(("switch", "interval", "free"), gains, strict=True)
    }
    d = (high - low).ravel()
    t = (y - low).ravel()
    for k, r, control in (
        ("current", log, "current10"),
        ("peak", np.maximum.accumulate(log, axis=-1), "first10"),
    ):
        z, gap = iso.solve(r.ravel(), d, t)
        loss = ((t - d * z) ** 2).mean()
        assert loss <= min(a.mean(), b.mean(), losses[control]) + 1e-12
        assert loss >= out["free"]["hindsightBrier"] - 1e-12
        out[k] = row(loss, gap) | {"levels": len(np.unique(z))}
    return {"best": best, "bestBrier": ref, "policies": out}


def report():
    check()
    doc = b.fresh.read(evidence.PATH)
    reference = json.loads((root / "rtm-autoresearch-1043-evidence.json").read_bytes())
    assert reference["forecasts"] == evidence.digest(doc) == SOURCE
    forecasts, key = evidence.fixed.direct.controls()
    assert key == evidence.fixed.FROZEN
    inputs = evidence.score.controls()
    panels = {}
    for k, v in forecasts.items():
        log = np.asarray(doc["outputs"][k]["logBF"])
        panels[k] = bound(
            log, inputs[k][1], v["low_learned"], v["age_both"], reference[k]["brier"]
        )
    return {
        "run": 1052,
        "source": SOURCE,
        "heldTargets": 12288,
        "newTargets": 0,
        "panels": panels,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report())
