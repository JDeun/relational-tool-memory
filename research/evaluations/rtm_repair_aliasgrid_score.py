"""R7049. Keep the same switch-time gate across interpolation and precision."""

import numpy as np
import rtm_repair_aliasdrift_score as prior
import rtm_repair_aliasgrid_policy as src

io, PINS = src.io, src.PINS
DEST = src.file(7049, "score")
LOCK = "82ee5dbfaa4020fdf8e130571304e44332d50ffff66e6784a63f3b039b0e623c"
COMMIT = "e1945c93117a2514e3314c57a5e99491a90a42ac"


def assess(risk, baseline):
    curves = risk[..., 1:-1].mean(-2)
    fixed = baseline[:, 1:-1, 1:].mean(0)
    avg = curves.mean(-1)
    delta = fixed.mean(0).min() - avg
    wins = (curves < fixed.min(1) - 1e-12).sum(-1)
    passed = (delta >= 0.002 - 1e-12) & (wins >= 42)
    last = abs(avg[-1] - avg[-2])
    stable = (~passed[2:]).all(0) & (last < 0.0001)
    return {
        "mean": avg,
        "gain": delta,
        "wins": wins,
        "accepted": passed,
        "lastChange": last,
        "stable": stable,
    }


def replay(p):
    rows = []
    reversals = []
    for g in src.SIZES:
        buy = p["buy" + str(g)]
        to = p["next" + str(g)]
        start = g // 2
        rows.append([prior.boundaries(x, to, start) for x in buy])
        reversals.append((buy[:, :, :-1] & ~buy[:, :, 1:]).any(-1).sum(-1))
    calls, miss = np.moveaxis(np.array(rows), -1, 0)
    return {
        "calls": calls,
        "miss": miss,
        "risk": miss + src.prior.old.FEE * calls,
        "reverseSteps": np.array(reversals),
    }


def report():
    if PINS[7048] != LOCK:
        raise ValueError("Unfrozen numerical sensitivity rules")
    p = io.load(src.DEST, LOCK)
    original = io.load(prior.DEST, PINS[7046])
    out = replay(p)
    for key in ("risk", "miss", "calls"):
        np.testing.assert_array_equal(out[key][2, 0], original[key][:, :, 0])
    out.update(assess(out["risk"], original["risk"]))
    out["monotone"] = np.asarray((out["reverseSteps"][:, 1] == 0).all())
    return {
        "run": 7049,
        "registration": src.REG,
        "freeze": LOCK,
        "commit": COMMIT,
        "sources": [PINS[7046], PINS[7048]],
        "grids": src.SIZES,
        "variants": src.VARIANTS,
        "layout": "Denominator, planning variant, starting regime and number of initial steps for costs and rates. ReverseSteps counts decision times with any buy-to-skip reversal as p rises. Use the same best fixed and per-boundary tests as R7046.",
    }, out


if __name__ == "__main__":
    io.save(DEST, *report())
