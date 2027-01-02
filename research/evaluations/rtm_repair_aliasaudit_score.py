"""R7043. Price independent audits and measure stale trust after a change."""

import numpy as np
import rtm_repair_aliasaudit_policy as src
import rtm_repair_aliasbind_policy as read
import rtm_repair_aliasbind_score as old

io, PINS = src.io, src.PINS
DEST = src.file(7043, "score")
LOCK = "9549e487ff601a6ce247a2542f55747ae578465526ebc43d7b4696d6ce98ebc7"
COMMIT = "4c183ba6e4d8721ebf863c798dd060fe027c89d6"


def run(p, env):
    if (
        env.ndim != 2
        or env.shape[1] != src.N
        or not (np.isfinite(env) & (env >= 0) & (env <= 1)).all()
    ):
        raise ValueError("Invalid regime schedule")
    n = src.N
    state = np.zeros((len(env), 5, n + 1, n + 1))
    state[:, :, 0, 0] = 1
    fraction = np.zeros((len(env), 5, n))
    zeros = np.zeros_like(p["buy"][0])
    for t in range(n):
        if t % 16 == 0:
            state[:, 4] = 0
            state[:, 4, 0, 0] = 1
        act = np.stack(
            [p["buy"][t], p["greedy"][t], ~zeros, zeros, p["buy"][48 + t % 16]]
        )
        inspected = state * act
        fraction[:, :, t] = inspected.sum((-1, -2))
        prob = src.conditional(env[:, t])[:, None, None, None]
        # Conflict and uninspected agreement leave n,k unchanged.
        paid = src.AGREE * inspected
        state -= paid
        state[:, :, 1:, :-1] += paid[:, :, :-1, :-1] * (1 - prob)
        state[:, :, 1:, 1:] += paid[:, :, :-1, :-1] * prob
        np.testing.assert_allclose(state.sum((-1, -2)), 1, rtol=0, atol=1e-13)
    fraction = fraction.clip(0, 1)
    calls = 1 - src.AGREE * (1 - fraction)
    miss = src.AGREE * (1 - fraction) * src.conditional(env[:, None, :])
    return {
        "fraction": fraction,
        "calls": calls,
        "miss": miss,
        "risk": miss + src.FEE * calls,
    }


def rates(miss, choice, index):
    err = miss.mean(-1)
    joint = (
        np.where(np.eye(2, dtype=bool), 1 - err[..., None, None], err[..., None, None])
        / 2
    )
    return old.evaluate(choice, index, joint)[0]


def comparison(out, env, choice, index):
    avg = out["risk"].mean(-1)
    pooled = avg[:2].mean(0)
    actual = out["calls"][:2, 0].mean()
    prob = 1 - (1 - actual) / src.AGREE
    equal_miss = (1 - actual) * src.conditional(env[:2, None, :])
    equal_risk = equal_miss.mean() + src.FEE * actual
    equal_rate = rates(equal_miss, choice, index)
    main = out["rate"][:2, 0, :, 0].mean((0, -1))
    match = equal_rate[:, 0, :, 0].mean((0, -1))
    gain = np.array([pooled[2:4].min() - pooled[0], equal_risk - pooled[0]])
    reset = avg[-2:, 0].mean() - avg[-2:, 4].mean()
    # With access to each true regime's realized call rate, a fixed-rate
    # schedule can reproduce that regime's errors. It is not a live policy.
    regime = (1 - out["calls"][:2].mean(-1)) * src.conditional(env[:2, :1])
    np.testing.assert_allclose(regime, out["miss"][:2].mean(-1), atol=1e-13, rtol=0)
    return {
        "fixedProbability": np.asarray(prob),
        "fixedRisk": np.asarray(equal_risk),
        "fixedRate": equal_rate,
        "gain": gain,
        "resetGain": np.asarray(reset),
        "ticketGain": main - match,
        "useful": np.asarray((gain >= 0.005 - 1e-12).all()),
        "resetPass": np.asarray(reset >= 0.005 - 1e-12),
        "ticketPass": np.asarray(((main - match) >= 0.005 - 1e-12).all()),
    }


def report():
    if PINS[7042] != LOCK:
        raise ValueError("Changed inspections")
    p = io.load(src.DEST, LOCK)
    data = io.load(src.panel.DEST, PINS[7036])
    frozen = io.load(read.DEST, PINS[7039])
    out = run(p, p["env"])
    np.testing.assert_allclose(
        out["risk"][:2, 0].sum() / 2, p["value"][0, 0, 0], rtol=0, atol=1e-12
    )
    args = frozen["choice"], data["index"]
    out["rate"] = rates(out["miss"], *args)
    out.update(comparison(out, p["env"], *args))
    return {
        "run": 7043,
        "registration": src.REG,
        "sources": [PINS[n] for n in (7036, 7039, 7040, 7042)],
        "freeze": LOCK,
        "commit": COMMIT,
        "rules": src.RULES,
        "methods": read.METHODS,
        "layout": "True schedule, policy and time for agreement inspection probability, calls, miss and risk. Rate replaces time with model, reader and ticket. Fixed comparison always inspects conflicts with constant agreement inspection probability matching average spend over the first two worlds. Reset gain averages the two transition schedules.",
    }, out


if __name__ == "__main__":
    io.save(DEST, *report())
