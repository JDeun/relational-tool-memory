"""R7904. Test inference-only masking and isolate actual rescues and regressions."""

import numpy as np
import rtm_repair_memomasknum_policy as p
from rtm_repair_memoretrust_score import adjusted

io, PINS, src = p.io, p.PINS, p.src
LOCK = "a12e6fdfa690acfc80392d510b87a9b2b009e002cd999e57bdfe9a54636c865f"
COMMIT = "a967d7c06ab050e9282ee64d0bf50314c5b7d96d"
DEST = src.file(7904, "score")
RATES = ((0, 0), (0.25, 0.1), (0.1, 0.25), (0.25, 0.25))


def regime(v, old, new):
    out = np.zeros((2, 64, 2, 19))
    for t, e, f in np.ndindex(2, 2, 2):
        weight = (old if e else 1 - old) * (new if f else 1 - new) / 2
        out += weight * (1 + (1 - 2 * t) * v[:, :, :, t ^ e, t ^ f]) / 2
    return out.reshape(2, 16, 4, 2, 19).mean((2, 3))


def corrections(d, v):
    diff = d["runs"][:, :2, 1] != d["runs"][:, :2, 2]
    result = []
    for j in range(2):
        flag = diff[:, :: 1 if j == 0 else -1]
        np.testing.assert_array_equal(flag.reshape(16, 8).sum(1), 6)
        pairs = []
        for t in range(2):
            before = (1 + (1 - 2 * t) * v[:, :, :, t ^ (j == 0), t ^ (j == 1)]) / 2
            after = (1 + (1 - 2 * t) * v[:, :, :, t, t]) / 2
            delta = after - before
            stats = np.stack(
                [before, after, delta.clip(min=0), (-delta).clip(min=0)], -1
            )
            pairs.append(stats[:, flag].reshape(2, 16, 6, 19, 4).mean(2))
        result.append(np.mean(pairs, 0))
    return np.stack(result, 2)


def evaluate(d, z, raw):
    v = z["vote"]
    if v.shape != (2, 64, 2, 2, 2, 19) or not np.isin(v, [-1, 0, 1]).all():
        raise ValueError("Invalid predictions")
    g = np.stack([regime(v, *rates) for rates in RATES], 2)
    m = g.mean(2)
    clean = g[:, :, 0]
    gain = clean[:, :, :1] - clean[:, :, [1, 2, 3]]
    lead = (
        clean[:, :, :1]
        - clean[:, :, [4, 5, 6, 7, 14, 8, 9, 10, 11, 15, 12, 16, 17, 18]]
    )
    noisy = (g[:, :, 1:, :1] - g[:, :, 1:, [3, 1]]).mean(1)
    c = corrections(d, v)
    net = c[..., 1] - c[..., 0]
    np.testing.assert_allclose(net, c[..., 2] - c[..., 3], atol=1e-12, rtol=0)
    change = net[..., 0] - net[..., 3]
    a, b = adjusted(gain), adjusted(lead)
    keep = (
        (gain.mean(1) >= 0.02).all(1)
        & (a <= 0.05).all(1)
        & (noisy >= -0.01 - 1e-12).all((1, 2))
        & (change.mean(1) >= -0.02 - 1e-12).all(1)
    )
    superior = (lead.mean(1) >= 0.02).all(1) & (b <= 0.05).all(1)
    control = np.stack([r["control"] for r in raw])
    if control.shape != (2, 2, 120, 4) or not np.isfinite(control).all():
        raise ValueError("Missing general prompts")
    kl = control[..., 1].mean(2)
    changed = (control[..., 2] != control[..., 3]).mean(2)
    preserved = (
        (control[..., 0] == 0).all((1, 2))
        & (kl <= 0.02).all(1)
        & (changed <= 0.05).all(1)
    )
    return {
        "groups": g,
        "summary": m.mean(1),
        "overall": g.mean(1),
        "corrections": c,
        "gain": gain.mean(1),
        "lead": lead.mean(1),
        "repairGain": change.mean(1),
        "adjusted": a,
        "againstDirect": b,
        "noisy": noisy,
        "keep": keep & preserved,
        "superior": superior & keep & preserved,
        "kl": kl,
        "changed": changed,
        "preserved": preserved,
    }


def report():
    if PINS[7903] != LOCK:
        raise ValueError("Changed predictions")
    raw = [io.load(src.file(n, m), PINS[n]) for n, m in enumerate(src.MODELS, 7901)]
    return {
        "run": 7904,
        "registration": src.REG,
        "sources": [PINS[n] for n in (7900, 7901, 7902, 7903)],
        "freeze": LOCK,
        "commit": COMMIT,
        "rates": RATES,
        "layout": "Model, family, error regime, readout. Corrections by model, family, slot, method then before, after, helped, hurt. Only correctable records.",
    }, evaluate(io.load(src.DEST, PINS[7900]), io.load(p.DEST, LOCK), raw)


if __name__ == "__main__":
    io.save(DEST, *report())
