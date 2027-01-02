"""R8130. Rebuild all six paths and independently audit effects and comparisons."""

import numpy as np
import rtm_repair_memotimed_policy as p
from rtm_repair_memotimed_replay import replay

io, PINS = p.io, p.PINS
DEST = p.file(8130, "verify")


def gains(y):
    return np.stack(
        [y[..., 0] - y[..., 5], y[..., 0] - np.maximum.reduce(y[..., 1:5], axis=-1)],
        axis=-1,
    )


def effects(h, truth, paths):
    out = np.zeros((2, 2, 2, 5), int)
    for i, j, t in np.argwhere(h["review"][..., 0] >= 0):
        for k, start in enumerate((h["pre"][i, j, t, 0], h["shadow"][i, j, t])):
            u = t + 2 * k
            if u >= 24:
                continue
            a = int(start == truth[i, j, u])
            b = int(paths[i, j, u, 0] == truth[i, j, u])
            out[i, t % 2, k] += [1, a, b, max(0, b - a), max(0, a - b)]
    return out


def audit(h, d, z):
    initial, truth, reverse, flag, fault = p.old.generate(p.SEED)
    exact = (truth >> (1 - np.arange(24) % 2)) & 1
    past = d["keys"][
        256 + np.arange(128)[:, None] // 4 * 16, 4 + 2 * (np.arange(24) % 2)
    ]
    eq = np.testing.assert_array_equal
    for k, a in {
        "initial": initial,
        "flag": flag,
        "obs": exact ^ fault,
        "archive": exact ^ past,
    }.items():
        eq(h[k], a)
    for k, a in {"truth": truth, "reverse": reverse, "fault": fault}.items():
        eq(z[k], a)
    checked = h["review"] >= 0
    eq(h["review"], np.where(checked, exact[..., None], -1))
    paths = replay(h)
    success = paths == truth[..., None]
    by = np.stack([success[:, i : i + 4].sum((1, 2)) for i in range(0, 128, 4)], 1)
    counts = by.sum(1)
    freq = np.array(
        [
            np.bincount(a, minlength=32)
            for a in np.random.default_rng(812802).integers(32, size=(4096, 32))
        ]
    )
    band = (
        np.percentile(gains(freq @ by), [2.5, 97.5], axis=1).transpose(1, 2, 0) / 3072
    )
    delta = gains(counts) / 3072
    improved = bool((delta[1] >= [0.02, 0.01]).all() and (band[1, :, 0] > 0).all())
    result = effects(h, truth, paths)
    diagnostic = np.zeros((2, 2, 6, 4), int)
    for t in range(24):
        chosen = (h["pre"][:, :, t] >> (1 - t % 2)) & 1
        event = 2 * (chosen != h["obs"][:, :, t, None]) + (
            chosen != exact[:, :, t, None]
        )
        diagnostic[:, t % 2] += (event[..., None] == np.arange(4)).sum(1)
    for k, a in {
        "trust": diagnostic,
        "byPair": by,
        "counts": counts,
        "rate": counts / 3072,
        "improved": improved,
        "effects": result,
        "delta": delta,
    }.items():
        eq(z[k], a)
    np.testing.assert_allclose(z["interval"], band, atol=1e-14, rtol=0)
    return {
        "counts": counts,
        "delta": delta,
        "interval": band,
        "effects": result,
        "improved": np.array(improved),
    }


def report():
    h = io.load(p.DEST, PINS[8128])
    d = io.load(p.source.DEST, PINS[8104])
    z = io.load(p.file(8129, "score"), PINS[8129])
    return {
        "run": 8130,
        "registration": p.REG,
        "sources": [PINS[i] for i in (8104, 8128, 8129)],
        "layout": "Dense Markov transition replay. Verification of source bits, intermediate decisions, schedules, the selective withholding branch, immediate and later outcomes and matched uncertainty intervals.",
    }, audit(h, d, z)


if __name__ == "__main__":
    io.save(DEST, *report())
