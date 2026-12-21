"""R6420. Verify the probability update separately from the frozen neural reader."""

from fractions import Fraction

import numpy as np
import rtm_repair_reweight_score as score
from rtm_repair_focus_audit import hit, resolved
from test_repair_reweight_reference import reference

io = score.io
PINS = score.PINS
DEST = score.data.file(6420, "verify")


def verify_branches(c, z, v, d, raw, p, grid):
    # Work with signed expected rewards rather than the library lookup table.
    topic = np.zeros(48, dtype=int)
    topic[raw["pairs"][:, 1]] = 1
    np.testing.assert_array_equal(topic, raw["topic"])
    text = (np.sign(p["text"]) * (1 - 2 * topic)).mean(-1)
    signed = score.direct.signed_mass(c, z) / z["weight"].sum()
    errors = []
    for j, n in enumerate(score.history.COUNTS):
        mass = np.stack([resolved(hit(r), n) for r in grid])
        rows = []
        for k in range(n + 1):
            estimate = score.direct.exact_mean(n, k)
            # The discrete rule also has an explicit abstention band.
            rule = score.history.infer(n, score.GRID)["action"][k]
            hard = Fraction(int(rule), 2)
            both = []
            for decoder, mu in enumerate((hard, estimate)):
                ref = reference(c, z, float(mu))
                idx = v[f"map{n}"][k, decoder]
                mask = idx >= 0
                errors.append(np.max(np.abs(ref[mask] - v["part"][idx[mask]])))
                direction = ref.sum(-1)
                sign = np.where(abs(direction) < 1e-14, 0, np.sign(direction))
                edge = np.stack(
                    [(sign * a).sum(-1) for a in (signed, signed[d["switch"]])]
                )
                choices = v[f"pick{n}"][k]
                np.testing.assert_allclose(choices.sum(-1), 1, rtol=0, atol=1e-14)
                if (choices[:, ~mask.all(-1)] > 0).any():
                    raise ArithmeticError("Unexecuted action")
                both.append(np.einsum("bra,pra->bp", edge, choices))
            rows.append(np.stack(both, -1))
        coef = np.stack(rows)
        effect = np.einsum(
            "rk,rkac->rac",
            mass,
            (1 - grid[:, None, None, None]) * coef[:, 0]
            + grid[:, None, None, None] * coef[:, 1],
        )
        expect = 0.61375 + 0.21375 * text[:, :, None, None, None] * effect
        measured = raw["rate"][:, :, 2:7, j]
        errors.append(np.max(abs(measured - expect[:, None])))
    return np.array(errors)


def report():
    c, z, _, _, d, v, _, p = score.inputs()
    raw = io.load(score.DEST, PINS[6419])
    ref = io.load(score.direct.DEST, PINS[6410])
    error = verify_branches(c, z, v, d, raw, p, score.GRID)
    np.testing.assert_allclose(error, 0, rtol=0, atol=1e-12)
    signed = (np.sign(p["text"]) * (1 - 2 * raw["topic"])).mean(-1)
    expected = 0.61375 + 0.4275 * signed[:, :, None, None] * (ref["direction"] - 0.5)
    sep = abs(raw["rate"][:, :, 2:7, :, :, 1, 1] - expected[:, None])
    np.testing.assert_allclose(sep, 0, rtol=0, atol=1e-12)
    return {
        "run": 6420,
        "registration": score.data.REG,
        "sources": [PINS[k] for k in (6376, 6378, 6407, 6410, 6412, 6418, 6419)],
        "layout": "Per-count errors for the two memory updates and an alternative signed reward calculation. Difference from the R6410 direction factorization on five new text readers.",
    }, {"error": error, "factor": sep}


if __name__ == "__main__":
    io.save(DEST, *report())
