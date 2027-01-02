"""R7868. Reveal only one audited observation and score the corrected ledger."""

import numpy as np
import rtm_repair_memoreviseprobe_policy as p
from rtm_repair_memoretrust_score import adjusted
from rtm_repair_memoreviseorder_score import OTHER

io, PINS, src = p.io, p.PINS, p.src
LOCK = "853480d18faaec6337e591cfdfccb6edf9f0486630c3de1d5f541336d51aac9e"
COMMIT = "541f04dff534629eda05eef0a7f3265f0a69265f"
DEST = p.file(7868, "score")


def outcomes(v, x, d):
    older = x["older"]
    if older.shape != (64, 2, 2, 2, 5, 7) or not ((older >= 0) & (older <= 1)).all():
        raise ValueError("Invalid probabilities")
    np.testing.assert_array_equal(x["rates"], p.RATES)
    different = d["runs"][:, :2, 1] != d["runs"][:, :2, 2]
    g = np.zeros((2, 64, 2, 5, 15, 8))
    changed = np.zeros((64, 2, 5, 7))
    a, b = p.RATES.T
    for t, e, f in np.ndindex(2, 2, 2):
        h, j = t ^ e, t ^ f
        mass = (a if e else 1 - a) * (b if f else 1 - b) / 2
        w = older[:, :, h, j]
        first = v[:, :, :, t, j]
        second = v[:, :, :, h, t]
        votes = (
            second[:, :, :, None, :, None]
            + w[None, :, :, :, None, :] * (first - second)[:, :, :, None, :, None]
        )
        points = (1 + (1 - 2 * t) * votes) / 2
        g[..., :7] += mass[:, None, None] * points
        none = (1 + (1 - 2 * t) * v[:, :, :, h, j]) / 2
        g[..., 7] += mass[:, None] * none[:, :, :, None, :]
        changed += mass[:, None] * (
            w * e * different[:, :, None, None]
            + (1 - w) * f * different[:, ::-1, None, None]
        )
    return g.reshape(2, 16, 8, 5, 15, 8).mean(2), changed.reshape(16, 8, 5, 7).mean(1)


def evaluate(d, z, x):
    v = z["vote"]
    if v.shape != (2, 64, 2, 2, 2, 15) or not np.isin(v, [-1, 0, 1]).all():
        raise ValueError("Invalid votes")
    groups, changed = outcomes(v, x, d)
    np.testing.assert_allclose(
        groups[..., 3], (groups[..., 0] + groups[..., 4]) / 2, atol=1e-12, rtol=0
    )
    avg = groups.mean(2)
    rates = changed.mean(1)
    shift = rates[None, :, :1] - rates[None, :, [1, 3]]
    gain = avg[:, :, 0, :1] - avg[:, :, 0, [3, 1, 2]]
    lead = avg[:, :, :1, 0] - avg[:, :, OTHER, 0]
    a, b, c = adjusted(shift)[0], adjusted(gain), adjusted(lead)
    useful = np.array((shift.mean(1) >= 0.01).all() and (a <= 0.05).all())
    keep = (gain.mean(1) >= [0.02, 0.01, 0.01]).all(1) & (b <= 0.05).all(1)
    superior = (lead.mean(1) >= 0.02).all(1) & (c <= 0.05).all(1)
    return {
        "groups": groups,
        "summary": avg.mean(1),
        "changed": changed,
        "shift": shift.mean(1)[0],
        "gain": gain.mean(1),
        "lead": lead.mean(1),
        "infoAdjusted": a,
        "adjusted": b,
        "againstDirect": c,
        "useful": useful,
        "keep": keep,
        "superior": superior,
    }


def report():
    if PINS[7867] != LOCK:
        raise ValueError("Changed selection")
    return {
        "run": 7868,
        "registration": p.REG,
        "sources": [PINS[7858], PINS[7861], LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Model, family, regime, method, policy. Changed is the probability of a different returned value by family, regime and policy.",
    }, evaluate(
        io.load(src.DEST, PINS[7858]),
        io.load(src.file(7861, "policy"), PINS[7861]),
        io.load(p.DEST, LOCK),
    )


if __name__ == "__main__":
    io.save(DEST, *report())
