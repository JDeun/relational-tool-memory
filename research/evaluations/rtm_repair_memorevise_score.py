"""R7862. Score paired answers and isolate actual rescues and regressions."""

import numpy as np
import rtm_repair_memorevise_policy as p
from rtm_repair_memoretrust_score import adjusted

io, PINS, src = p.io, p.PINS, p.src
LOCK = "b5d13ee75b473e6cec4b51260f77d635ad5a52a8d339143f15ac91fc38285543"
COMMIT = "541f04dff534629eda05eef0a7f3265f0a69265f"
DEST = src.file(7862, "score")
RATES = ((0, 0), (0.25, 0.1), (0.1, 0.25), (0.25, 0.25))


def regime(v, old, new):
    out = np.zeros((2, 64, 2, 15))
    for t, e, f in np.ndindex(2, 2, 2):
        weight = (old if e else 1 - old) * (new if f else 1 - new) / 2
        out += weight * (1 + (1 - 2 * t) * v[:, :, :, t ^ e, t ^ f]) / 2
    return out.reshape(2, 16, 4, 2, 15).mean((2, 3))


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
            pairs.append(stats[:, flag].reshape(2, 16, 6, 15, 4).mean(2))
        result.append(np.mean(pairs, 0))
    return np.stack(result, 2)


def evaluate(d, z, raw):
    v = z["vote"]
    if v.shape != (2, 64, 2, 2, 2, 15) or not np.isin(v, [-1, 0, 1]).all():
        raise ValueError("Invalid predictions")
    g = np.stack([regime(v, *rates) for rates in RATES], 2)
    m = g.mean(2)
    gain = m[:, :, :1] - m[:, :, [1, 5]]
    lead = m[:, :, :1] - m[:, :, [2, 3, 4, 6, 7, 12, 13, 14]]
    c = corrections(d, v)
    net = c[..., 1] - c[..., 0]
    np.testing.assert_allclose(net, c[..., 2] - c[..., 3], atol=1e-12, rtol=0)
    change = np.concatenate([net[..., 0], net[..., 0] - net[..., 1]], -1)
    a, b, k = adjusted(gain), adjusted(lead), adjusted(change)
    keep = (gain.mean(1) >= 0.01).all(1) & (a <= 0.05).all(1)
    superior = (lead.mean(1) >= 0.02).all(1) & (b <= 0.05).all(1)
    improve = (
        (change.mean(1) >= [0.02, 0.02, 0.01, 0.01]).all(1)
        & (k <= 0.05).all(1)
        & (c[:, :, :, 0, 3].mean(1) <= 0.05).all(1)
    )
    control = np.stack([r["control"] for r in raw])
    if control.shape != (2, 72, 4) or not np.isfinite(control).all():
        raise ValueError("Missing general prompts")
    kl = control[:, :, 1].mean(1)
    changed = (control[:, :, 2] != control[:, :, 3]).mean(1)
    preserved = (control[:, :, 0] == 0).all(1) & (kl <= 0.02) & (changed <= 0.05)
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
        "againstRepair": k,
        "keep": keep,
        "superior": superior,
        "improve": improve,
        "kl": kl,
        "changed": changed,
        "preserved": preserved,
    }


def report():
    if PINS[7861] != LOCK:
        raise ValueError("Changed predictions")
    raw = [io.load(src.file(n, m), PINS[n]) for n, m in enumerate(src.MODELS, 7859)]
    return {
        "run": 7862,
        "registration": src.REG,
        "sources": [PINS[n] for n in (7858, 7859, 7860, 7861)],
        "freeze": LOCK,
        "commit": COMMIT,
        "rates": RATES,
        "layout": "Model, family, error regime, readout. Corrections by model, family, slot, method then before, after, helped, hurt. Only correctable records.",
    }, evaluate(io.load(src.DEST, PINS[7858]), io.load(p.DEST, LOCK), raw)


if __name__ == "__main__":
    io.save(DEST, *report())
