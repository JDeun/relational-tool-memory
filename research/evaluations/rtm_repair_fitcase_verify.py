"""R7293. Refit coefficients and replay all physical and direct readouts independently."""

import numpy as np
import rtm_repair_fitcase_check as audit
import rtm_repair_fitcase_score as s
from rtm_repair_fitcase_ballots import verify
from rtm_repair_fitcase_counts import reduce_votes
from rtm_repair_reproduce import compare

p, io, PINS = s.p, s.io, s.PINS
DEST = p.file(7293, "verify")


def recompute(g, b, passed):
    delta = []
    gain = []
    for leave in range(-1, 8):
        mask = np.arange(8) != leave
        row = g[mask].mean(0)
        delta.append(row[:, :1] - row[:, 1:])
        gain.append((b[mask, :, 0] - b[mask, :, 1]).mean(0))
    z = np.stack(delta)
    error = np.stack(gain)
    result = (z[0] >= 0.01 - 1e-12) & (z[1:] > 1e-12).all(0) & passed[:, None]
    result[:, 2] &= z[0, :, 2] >= 0.03 - 1e-12
    return {
        "group": g,
        "brier": b,
        "gain": error,
        "delta": z,
        "accepted": result,
        "calibrated": error.min(0) > 1e-12,
        "both": np.array(result.all()),
    }


def report():
    index, f, mass = s.inputs()
    data, _, _, raws = p.prior.inputs()
    old = io.load(p.prior.DEST, PINS[7288])
    for k, v in (
        ("old", "raw"),
        ("use", "use"),
        ("calls", "calls"),
        ("stages", "stages"),
        ("passed", "passed"),
    ):
        np.testing.assert_array_equal(f[k], old[v])
    diffs = []
    for j, raw in enumerate(raws):
        beta = audit.fit(list(p.training(j)))
        x, part = audit.features(data, raw["hidden"])
        u = audit.probability(x, beta)
        actions = np.stack(
            [
                audit.select(v, part, old["confidence"], 2 * index[:, 0] + index[:, 1])
                for v in u
            ]
        )
        np.testing.assert_array_equal(actions, f["actions"][j])
        diffs.append(
            [
                np.max(abs(f[name][j] - val))
                for name, val in (("beta", beta), ("part", part), ("u", u))
            ]
        )
        verify(data, raw, old["state"], actions, f["small"][j], f["votes"][j])
    if not (np.array(diffs) <= 1e-9).all():
        raise ValueError("Changed fit")
    table = reduce_votes(index, f, mass)
    scores = recompute(table["group"], table["brier"], f["passed"])
    scores["frequency"] = table["frequency"]
    compare(io.load(s.DEST, PINS[7292]), scores)
    return {
        "run": 7293,
        "registration": p.REG,
        "sources": [PINS[n] for n in (*p.SOURCES, 7160, 7291, 7292)],
        "layout": "Max absolute discrepancies in coefficients, signed parts and predicted usefulness. Independent tally of both displays, calibration and voting.",
    }, {
        "errors": np.array(diffs),
        "calibrated": scores["calibrated"],
        "both": scores["both"],
    }


if __name__ == "__main__":
    io.save(DEST, *report())
