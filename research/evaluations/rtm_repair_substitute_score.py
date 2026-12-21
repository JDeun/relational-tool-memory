"""R6582. Score only requests without an inspection opportunity."""

import numpy as np
import rtm_repair_drift_score as old
import rtm_repair_substitute_policy as policy

io = policy.io
PINS = policy.PINS
stream = policy.stream
DEST = stream.file(6582, "score")
FREEZE = "bf9460ddd149c30e781206afcbe69ebbd8b78eba"


def tests(rate):
    diff = rate[:, 0] - rate[:, 4]
    high = rate[:, 0] - rate[:, policy.FLAGS].max(1)
    limited = np.concatenate(
        [diff[:, 2:] >= 0.005 - 1e-12, diff[:, :1] >= -0.001 - 1e-12], 1
    )
    strong = high[:, 2:] >= 0.001 - 1e-12
    return {
        "diff": diff,
        "bestGap": high,
        "limited": limited,
        "strong": strong,
        "passBoth": np.array(limited.all() and strong.all()),
    }


def report():
    a = io.load(old.data.DEST, PINS[6532])
    z = io.load(stream.DEST, PINS[6579])
    u = io.load(policy.DEST, PINS[6581])
    d = io.load(stream.mass.DEST, PINS[6441])
    topic = old.keys(a)[0]
    coeff = np.stack([old.edge(d, h, topic[z["ticket"]]) for h in z["clean"]])
    free = z["selected"] < 0
    if not (free.sum(-1) == 360).all():
        raise ValueError("Unbalanced coverage")
    gain = 0.21375 * u["choice"] * coeff
    path = 0.61375 + (gain * free).sum(-1) / 360
    phase = 0.61375 + (gain * free).reshape(*gain.shape[:-1], 3, 240).sum(-1) / 120
    np.testing.assert_allclose(path, phase.mean(-1), atol=1e-12, rtol=0)
    rate = path.mean(-1)
    return {
        "run": 6582,
        "registration": stream.REG,
        "freeze": FREEZE,
        "sources": [PINS[i] for i in (6441, 6532, 6579, 6581)],
        "rules": policy.RULES,
        "scenarios": stream.SCENARIOS,
        "layout": "Text model, rule, scenario, population and for path, trajectory. Uninspected requests only. Phase adds a terminal axis with three equal blocks. Limited gate ordered FRF, RFR, FFF. Strong uses best of four flag policies within model, condition and population.",
    }, {"topic": topic, "path": path, "phase": phase, "rate": rate, **tests(rate)}


if __name__ == "__main__":
    io.save(DEST, *report())
