"""R1671. Extremal Brier differences for fixed predictions, without reading labels."""

import numpy as np
import rtm_trust_cause_attention_fit as fit
import torch

seal, b = fit.seal, fit.net.b
LOCK = "b4b7a1db398e46e539cf1cf74c64560259983628defd066d036327c46acabee9"


def bound(a, c):
    p, q = [v[..., 1].sum(-1) for v in (a, c)]
    delta = q - p
    zero = delta * (p + q)
    one = delta * (p + q - 2)
    high = np.maximum(zero, one)
    low = np.minimum(zero, one)
    label = (q < p).astype(float)
    np.testing.assert_allclose(
        high, (q - label) ** 2 - (p - label) ** 2, atol=1e-15, rtol=0
    )
    tv = abs(a.sum(-1) - c.sum(-1)).sum(-1) / 2
    return {
        "upper": float(high.mean()),
        "lower": float(low.mean()),
        "excluded": bool(high.mean() < 0.0005 - 1e-12),
        "meanAbs": float(abs(delta).mean()),
        "maxAbs": float(abs(delta).max()),
        "meanStateTV": float(tv.mean()),
        "maxStateTV": float(tv.max()),
    }


def report():
    assert seal.sha(fit.PATH) == LOCK
    doc = b.fresh.read(seal.panel.PATH)
    held = b.fresh.read(seal.panel.HELD)
    assert (
        seal.digest(held) == seal.transfer.DIGEST
        and seal.digest(doc) == held["observations"]
    )
    valid = np.array(
        [doc["entries"][str(i)]["matched"] for i in seal.panel.VERSIONS], bool
    )
    assert valid.shape == (8, 32) and (valid.reshape(8, 2, 16).sum(-1) == 8).all()
    with np.load(fit.PATH, allow_pickle=False) as f:
        assert tuple(f["names"]) == fit.ARMS
        z = dict(zip(fit.ARMS, f["joint"].reshape(8, 8, 32, 64, 4, 2), strict=True))
    results = {}
    for k, t in (("usual", 0), ("shifted", 4)):
        sl = slice(t, t + 4)

        def take(name, sl=sl):
            return z[name][sl][valid[sl]]

        results[k] = {
            name: bound(take("internal"), take(name))
            for name in ("no_episode", "same_tangent", "tangent")
        }
    return {"run": 1671, "source": LOCK, "newTargets": 0, "panels": results}


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report())
