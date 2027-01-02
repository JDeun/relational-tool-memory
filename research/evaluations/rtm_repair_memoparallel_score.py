"""R7922. Integrate deployment audits and test trust and readout effects."""

import numpy as np
import rtm_repair_memoparallel_policy as p
from rtm_repair_memoretrust_score import adjusted

io, PINS, src = p.io, p.PINS, p.src
LOCK = "c166d25bd1d4498e8659542baa8123fe83871233e6d8061186daaca9452ae2ef"
COMMIT = "cd5fad22e11b961b5bf8685adf5b8c19fecc9f91"
DEST = src.file(7922, "score")
PRIMARY = (9, 4)
DIRECT = (1, 2, 3, 5, 6, 7, 8)


def regime(v, rates, mix):
    old, recent = rates
    out = np.zeros((2, 3, 64, 2, 9))
    for t, e, f in np.ndindex(2, 2, 2):
        weight = (old if e else 1 - old) * (recent if f else 1 - recent) / 2
        out += weight * (1 + (1 - 2 * t) * v[:, :, :, :, t ^ e, t ^ f]) / 2
    profiles = out.reshape(2, 3, 16, 4, 2, 9).mean((3, 4))
    pooled = np.einsum("mpfr,p->mfr", profiles, mix)
    # Keep the same internal reader and supply only the neutral profile.
    return np.concatenate((pooled, profiles[:, 1, :, :1]), axis=-1)


def evaluate(z, raw):
    v = z["vote"]
    if v.shape != (2, 3, 64, 2, 2, 2, 9) or not np.isin(v, [-1, 0, 1]).all():
        raise ValueError("Invalid predictions")
    np.testing.assert_array_equal(z["rates"], p.RATES)
    np.testing.assert_allclose(z["mix"], p.mix(), atol=1e-12, rtol=0)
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
    a, b = adjusted(gain), adjusted(lead)
    keep = (gain.mean(1) >= 0.01 - 1e-12).all(1) & (a <= 0.05).all(1)
    superior = (lead.mean(1) >= 0.02 - 1e-12).all(1) & (b <= 0.05).all(1)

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
        "adjusted": a,
        "againstDirect": b,
        "keep": keep & preserved,
        "directPass": superior,
        "superior": superior & keep & preserved,
        "kl": kl,
        "changed": changed,
        "preserved": preserved,
    }


def report():
    if PINS[7921] != LOCK:
        raise ValueError("Changed predictions")
    raw = [io.load(src.file(n, m), PINS[n]) for n, m in enumerate(src.MODELS, 7919)]
    return {
        "run": 7922,
        "registration": src.REG,
        "sources": [PINS[n] for n in (7918, 7919, 7920, 7921)],
        "freeze": LOCK,
        "commit": COMMIT,
        "rates": p.RATES.tolist(),
        "methods": (*p.METHODS, "internal neutral"),
        "layout": "Model, family, true error pair, readout. The final column always supplies neutral trust. Gain compares neutral and static. Lead compares external, constant, direct, wide, state wide, disabled and ridge.",
    }, evaluate(io.load(p.DEST, LOCK), raw)


if __name__ == "__main__":
    io.save(DEST, *report())
