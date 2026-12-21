"""R7185. Replay the wider comparison independently and check previous readers."""

import numpy as np
import rtm_repair_widefusion_score as score
from rtm_repair_widefusion_check import extra
from rtm_repair_widefusion_counts import totals

p = score.p
io, PINS = score.io, score.PINS
DEST = p.file(7185, "verify")


def validate(f, j, values):
    e, u, drop, choices = values
    errs = np.array(
        [
            abs(e - f["episode"][j]).max(),
            abs(u - f["u"]).max(),
            abs(drop - f["drop"]).max(),
        ]
    )
    if (
        not np.isfinite(errs).all()
        or (errs > 1e-8).any()
        or not np.array_equal(choices, f["bank"][j, :, 25:])
    ):
        raise ValueError("Different direct reader reconstruction")
    return errs


def report():
    f = io.load(p.DEST, PINS[7183])
    prior = io.load(p.prior.DEST, PINS[7174])
    data = io.load(p.panel.src.DEST, PINS[7168])
    passed = io.load(p.panel.src.file(7173, "verify"), PINS[7173])["passed"]
    mass = io.load(p.prior.old.cal.file(7160, "score"), PINS[7160])["mass"]
    result = io.load(score.DEST, PINS[7184])
    if not np.array_equal(prior["bank"], f["bank"][:, :, :25]):
        raise ValueError("Changed original readers")
    error = []
    for j, name in enumerate(p.panel.src.MODELS):
        raw = io.load(p.panel.src.file(7169 + j, name), PINS[7169 + j])
        error.append(validate(f, j, extra(data, raw)))
    expected = totals(f["bank"], prior["state"], mass, data["index"], passed)
    if result.keys() != expected.keys() or not all(
        np.allclose(result[k], v, atol=1e-12, rtol=0) for k, v in expected.items()
    ):
        raise ValueError("Different aggregation")
    return {
        "run": 7185,
        "registration": p.REG,
        "sources": [PINS[n] for n in (7160, 7168, 7169, 7170, 7173, 7174, 7183, 7184)],
        "layout": "Maximum independent replay discrepancies for episode score, u and cosine-removed readout per model. Checks all extra decisions, original bank and aggregated contrasts.",
    }, {
        "errors": np.array(error),
        "matched": np.array([prior["bank"].size, f["bank"][:, :, 25:].size]),
        "both": expected["both"],
        "passed": passed,
    }


if __name__ == "__main__":
    io.save(DEST, *report())
