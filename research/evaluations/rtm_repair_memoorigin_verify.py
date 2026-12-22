"""R8133. Enumerate source hypotheses, verify observations and reconstruct scores."""

import numpy as np
import rtm_repair_memoorigin_policy as p
from rtm_repair_memoorigin_replay import replay

io, PINS = p.io, p.PINS
DEST = p.file(8133, "verify")


def gain(loss):
    return np.minimum(loss[..., 1], loss[..., 2]) - loss[..., 0]


def audit(h, z):
    eq = np.testing.assert_array_equal
    shared, latent, flags, errors, bits = p.env()
    truth = bits @ np.array([2, 1])
    for k, v in {"shared": shared, "latent": latent, "truth": truth}.items():
        eq(z[k], v)
    original = bits[np.arange(1024)[:, None, None], np.arange(8)[:, None], h["choice"]]
    for k, v in {
        "flag": flags[:, :, :4],
        "errors": errors[:, :, :4],
        "current": flags[:, :, 4:],
        "obs": bits ^ errors[:, :, 4:],
        "review": original,
    }.items():
        eq(h[k], v)
    posterior = replay(h)
    ll = -(np.eye(4)[truth][:, :, None, :] * np.log(posterior)).sum(-1)
    loss = []
    for i, idx in enumerate((shared == 0, shared == 1, shared >= 0)):
        loss.append(ll[idx].sum((0, 1)) / (8 * idx.sum()))
        before = h["pre"][idx] == truth[idx, :, None]
        after = h["paths"][idx] == truth[idx, :, None]
        corrected = np.stack(
            [before, after, after & ~before, before & ~after], axis=-1
        ).sum((0, 1))
        eq(z["correction"][i], corrected)
        eq(z["n"][i], 8 * idx.sum())
        eq(z["accuracy"][i], corrected[:, :2] / (8 * idx.sum()))
        for c in (0, 1):
            report = h["obs"][idx, :, c, None]
            rejected = ((h["pre"][idx] >> (1 - c)) & 1) != report
            correct = report != bits[idx, :, c, None]
            eq(
                z["rejections"][i, :, c],
                np.stack([rejected, rejected & correct], -1).sum((0, 1)),
            )
    loss = np.stack(loss)
    by = np.array([chunk.mean((0, 1)) for chunk in np.split(ll, 32)])
    freq = np.array(
        [
            np.bincount(a, minlength=32)
            for a in np.random.default_rng(813102).integers(32, size=(4096, 32))
        ]
    )
    band = np.percentile(gain(freq @ by / 32), [2.5, 97.5])
    delta = gain(loss)
    passed = bool(delta[2] >= 0.005 and band[0] > 0 and min(delta[:2]) >= -0.01)
    eq(z["improved"], passed)
    for k, v in {"nll": loss, "byPair": by, "delta": delta, "interval": band}.items():
        np.testing.assert_allclose(z[k], v, rtol=0, atol=1e-12)
    return {"nll": loss, "delta": delta, "interval": band, "improved": np.array(passed)}


def report():
    h = io.load(p.DEST, PINS[8131])
    z = io.load(p.file(8132, "score"), PINS[8132])
    return {
        "run": 8133,
        "registration": p.REG,
        "sources": [PINS[8131], PINS[8132]],
        "layout": "Exact enumeration of two shared and 256 independent assignments, both original approval bits, service choices and reselected loss comparisons.",
    }, audit(h, z)


if __name__ == "__main__":
    io.save(DEST, *report())
