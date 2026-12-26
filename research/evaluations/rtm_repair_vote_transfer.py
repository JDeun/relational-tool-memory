"""R6145. Apply the purchased-prefix policies with assumed error fixed at 10%."""

import rtm_repair_vote_score as score

plan = score.plan
PINS = plan.PINS
io = plan.io
DEST = plan.file(6145, "vote-transfer")


def report():
    z = io.load(score.DEST, PINS[6144])
    r = plan.RATES.index(plan.F(1, 10))
    out = {
        k.removeprefix("cross_"): a[:, :, r]
        for k, a in z.items()
        if k.startswith("cross_")
    }
    for name in ("cost", "failure", "purchases", "brier"):
        out["delta_" + name] = out[name][..., 4] - z[name][..., 4]
    if out["delta_cost"].min() < -1e-12:
        raise ValueError("Apparent suboptimal calibrated policy")
    out["saving"] = out["cost"].mean(1)[:, :4].min(-1) - out["cost"].mean(1)[:, 4]
    return {
        "run": 6145,
        "registration": plan.REG,
        "source": PINS[6144],
        "arms": plan.ARMS,
        "assumed": 0.1,
        "layout": "Layout, actual error, arm. Deltas compare adaptive policy to the same strategy with correct calibration. Positive is worse. Saving against best single fixed-count arm averaged over four rates.",
    }, out


if __name__ == "__main__":
    io.save(DEST, *report())
