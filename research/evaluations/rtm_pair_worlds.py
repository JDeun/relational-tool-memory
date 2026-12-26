"""R878. Empirical prediction limits from adjusting only the two source-quality weights."""

import numpy as np
import rtm_pair_periods as periods
import torch

b, ROOT = periods.b, periods.ROOT


def data():
    s, key = periods.signed.published()
    source, manifest, rows = periods.prepare(s, key)
    assert source == b.fresh.read(ROOT / "rtm-autoresearch-877-inputs.json.gz")
    saved = b.fresh.read(ROOT / "rtm-autoresearch-877-manifest.json.gz")
    assert periods.signed.digest(saved) == periods.signed.digest(manifest | {"numpy": saved["numpy"]})
    x = np.array([a["x"] for a in rows[4:]]).reshape(2, 128, 8, 16)
    prepared = np.array([a["x"] for a in source["sets"][4:]]).reshape(x.shape)
    target = periods.audit.labels(rows[4:], s, key).reshape(2, 128, 8)
    draws = manifest["draws"][128:]
    latent = np.array([d["simulation"] for d in draws], bool).reshape(2, 128, 3)
    obs = np.array([[a, c, *bits] for a, c, bits in (d["observed"] for d in draws)]).reshape(2, 128, 5)
    truth = x[..., 0, [10, 11, 14, 15]].sum(-1) > 0.25
    return periods.marginal(x[..., :8], 0), truth, obs, latent, prepared, target


def closest(a, c, y):
    d = c - a
    denom = (d**2).sum(-1, keepdims=True)
    dot = ((y - a) * d).sum(-1, keepdims=True)
    w = np.divide(dot, denom, out=np.zeros_like(dot), where=denom > 0).clip(0, 1)
    common = a + w * d
    for edge in (a, c):
        assert np.min(((common - y) * (edge - common)).sum(-1)) >= -1e-12
    return common, np.clip(y, np.minimum(a, c), np.maximum(a, c))


def assess(mass, truth, obs, latent, x, y):
    joint = 2 * x[..., 8:].reshape(*y.shape, 2, 2, 2)
    weights = joint.sum((-1, -2))
    outcome = joint[..., 1].sum(-1)
    a, c = np.moveaxis(outcome / weights, -1, 0)
    original = outcome.sum(-1)
    np.testing.assert_allclose(a + (c - a) * weights[..., 1], original, rtol=0, atol=1e-12)
    for i, (_, _, *bits) in enumerate(obs):
        for k, z in enumerate((a, c)):
            scale = periods.trial.repeated.law(bits, *periods.WORLDS[k])
            value = mass[i] * scale[:, None]
            np.testing.assert_allclose(value[..., 1].sum(-1) / value.sum((-1, -2)), z[i], atol=1e-12, rtol=0)
    common, free = closest(a, c, y)
    off, on = np.moveaxis(mass[..., 1] / mass.sum(-1), -1, 0)
    pred = {
        "direct": original,
        "world": np.where((latent[:, 0] ^ latent[:, 1])[:, None], c, a),
        "truth": np.where(truth[:, None], on, off),
        "shared": common,
        "free": free,
    }
    brier = {k: float(np.mean((p - y) ** 2)) for k, p in pred.items()}
    gain = {k: brier["direct"] - v for k, v in brier.items()}
    assert gain["free"] + 1e-12 >= max(gain["world"], gain["shared"], 0)
    return {
        "brier": brier,
        "gain": gain,
        "meanSpan": float(np.abs(a - c).mean()),
        "sharedBelow": gain["shared"] < 0.001,
        "freeBelow": gain["free"] < 0.001,
    }


def report():
    arrays = data()
    panels = {name: assess(*(a[i] for a in arrays)) for i, name in enumerate(("827", "848"))}
    return {
        "run": 878,
        "heldTargets": 2048,
        "newTargets": 0,
        "simulated": True,
        "usesHeldLabels": True,
        "panels": panels,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report())
