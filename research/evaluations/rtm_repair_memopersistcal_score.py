"""R7940. Assess the frozen history-to-profile maps on the new tools."""

import numpy as np
import rtm_repair_memopersistcal_policy as p
from rtm_repair_memoparallel_score import DIRECT
from rtm_repair_memoretrust_score import adjusted

io, PINS = p.io, p.PINS
LOCK = "1f715e042f47dcc1733a5cbab333937fe8fa98a64118bee002097ccf14416ace"
COMMIT = "9a7ce64672fcc7b38166dcc8b57037f6da74c813"
DEST = p.file(7940, "score")


def evaluate(z, x, base):
    raw = p.grid(z)
    calibrated = (raw * x["mix"][:, None]).sum(-1)
    fixed = (raw[..., 0, :] * z["mix"]).sum(-1)
    neutral = raw[..., 0, 1]
    np.testing.assert_allclose(base["groups"][..., 0], fixed, atol=1e-12, rtol=0)
    np.testing.assert_allclose(base["groups"][..., 9], neutral, atol=1e-12, rtol=0)
    g = np.concatenate((calibrated, fixed[..., None], neutral[..., None]), -1)
    avg = g.mean(2)
    gain = avg[..., :1] - avg[..., 9:]
    lead = avg[..., :1] - avg[..., DIRECT]
    guard = (g[..., 0] - g[..., 9]).mean(1)
    a, b = adjusted(gain), adjusted(lead)
    preserved = base["preserved"]
    keep = (
        (gain.mean(1) >= 0.005 - 1e-12).all(1)
        & (a <= 0.05).all(1)
        & (guard >= -0.01 - 1e-12).all(1)
        & preserved
    )
    direct = (lead.mean(1) >= 0.02 - 1e-12).all(1) & (b <= 0.05).all(1) & preserved
    return {
        "groups": g,
        "summary": avg.mean(1),
        "gain": gain.mean(1),
        "lead": lead.mean(1),
        "adjusted": a,
        "againstDirect": b,
        "guard": guard,
        "keep": keep,
        "directPass": direct,
        "preserved": preserved,
        "superior": keep & direct,
    }


def report():
    import rtm_repair_memopersist_data as src

    if LOCK != PINS[7939]:
        raise ValueError("Changed profile decisions")
    return {
        "run": 7940,
        "registration": p.REG,
        "sources": [PINS[n] for n in (7933, 7934, 7939)],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Model, field, true pair and nine calibrated paths followed by the original internal threshold and neutral internal. No new training or model calls.",
    }, evaluate(
        io.load(src.file(7933, "policy"), PINS[7933]),
        io.load(p.DEST, LOCK),
        io.load(src.file(7934, "score"), PINS[7934]),
    )


if __name__ == "__main__":
    io.save(DEST, *report())
