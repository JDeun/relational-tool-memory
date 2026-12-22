"""R7949. Separate the effects of encoding, placement and individual channels."""

import numpy as np
import rtm_repair_memoseparate_policy as p
from rtm_repair_memoretrust_score import adjusted

io, PINS, src = p.io, p.PINS, p.src
LOCK = "285425e3d97d32ca80aefc5634a93db6625ab800ffa627f9ef0f2b2d7e71e699"
COMMIT = "422db273d9ddc0e99b4907160f39b7847e4fbe70"
DEST = src.file(7949, "score")
PRIMARY = (3, 10)
DIRECT = (1, 2, 5, 6, 7, 8, 11, 12, 13)
DIAGNOSTIC = (4, 9, 14, 15, 16)


def regime(v, rates, mix):
    old, recent = rates
    out = np.zeros((2, 3, 64, 2, len(p.METHODS)))
    for t, e, f in np.ndindex(2, 2, 2):
        weight = (old if e else 1 - old) * (recent if f else 1 - recent) / 2
        out += weight * (1 + (1 - 2 * t) * v[:, :, :, :, t ^ e, t ^ f]) / 2
    profiles = out.reshape(2, 3, 16, 4, 2, len(p.METHODS)).mean((3, 4))
    return np.einsum("mpfr,p->mfr", profiles, mix)


def evaluate(z, raw):
    v = z["vote"]
    if (
        v.shape != (2, 3, 64, 2, 2, 2, len(p.METHODS))
        or not np.isin(v, [-1, 0, 1]).all()
    ):
        raise ValueError("Invalid predictions")
    np.testing.assert_array_equal(z["rates"], p.RATES)
    np.testing.assert_allclose(z["mix"], p.mix(), atol=1e-12, rtol=0)
    np.testing.assert_array_equal(
        v[..., 9], np.broadcast_to(v[:, 1:2, ..., 0], v[..., 9].shape)
    )
    groups = np.stack(
        [
            regime(v, rates, mix)
            for rates, mix in zip(z["rates"], z["mix"], strict=True)
        ],
        2,
    )
    avg = groups.mean(2)
    gain = avg[..., :1] - avg[..., PRIMARY]
    lead = avg[..., :1] - avg[..., DIRECT]
    diagnostic = avg[..., :1] - avg[..., DIAGNOSTIC]
    a, b, c = adjusted(gain), adjusted(lead), adjusted(diagnostic)
    keep = (gain.mean(1) >= 0.01 - 1e-12).all(1) & (a <= 0.05).all(1)
    direct = (lead.mean(1) >= 0.02 - 1e-12).all(1) & (b <= 0.05).all(1)

    control = np.stack([r["control"] for r in raw])
    if control.shape != (2, 3, 2, 120, 4) or not np.isfinite(control).all():
        raise ValueError("Missing general prompts")
    kl = control[..., 1].mean(3)
    changed = (control[..., 2] != control[..., 3]).mean(3)
    preserved = (
        (control[..., 0] == 0).all((1, 2, 3))
        & (kl <= 0.02).all((1, 2))
        & (changed <= 0.05).all((1, 2))
    )
    return {
        "groups": groups,
        "summary": avg.mean(1),
        "overall": groups.mean(1),
        "gain": gain.mean(1),
        "lead": lead.mean(1),
        "diagnostic": diagnostic.mean(1),
        "adjusted": a,
        "againstDirect": b,
        "againstDiagnostic": c,
        "keep": keep & preserved,
        "directPass": direct,
        "superior": keep & direct & preserved,
        "kl": kl,
        "changed": changed,
        "preserved": preserved,
    }


def report():
    if PINS[7948] != LOCK:
        raise ValueError("Changed predictions")
    raw = [io.load(src.file(n, m), PINS[n]) for n, m in enumerate(src.MODELS, 7946)]
    return {
        "run": 7949,
        "registration": src.REG,
        "sources": [PINS[n] for n in (7946, 7947, 7948)],
        "freeze": LOCK,
        "commit": COMMIT,
        "rates": p.RATES.tolist(),
        "methods": p.METHODS,
        "primary": PRIMARY,
        "direct": DIRECT,
        "diagnostic": DIAGNOSTIC,
        "layout": "Model, family, true error pair and reader. The primary, direct and diagnostic contrasts have separate Holm corrections. Diagnostic comparisons do not gate selection.",
    }, evaluate(io.load(p.DEST, LOCK), raw)


if __name__ == "__main__":
    io.save(DEST, *report())
