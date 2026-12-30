"""Compare diagnosis-focused interventions to return-focused decisions."""

import json

import numpy as np
import rtm_repair_memodaydory_ridgeoakgull as d
from rtm_repair_memodaydory_ridgeoakgull import a, b, c, f, g, u

SEEDS = range(256901001, 256901005)
ARMS = (
    *d.ARMS[: d.ARMS.index("first")],
    "value",
    "valuefull",
    "valuecross",
    "valuesame",
)
PROXY = np.array([[0.8, 0.2], [0.2, 0.8]])


def joint(state, small):
    if small:
        early, ongoing = state[1]
        m = b.mode(state)
        recurrent = (ongoing + 0.5 * early).sum(0)
        return np.stack((m - recurrent, recurrent))
    return (state[1:] + 0.5 * state[0]).sum((1, 2))


def gain(table, channel):
    obs = table @ channel.T
    mass = obs.sum(0)
    diff = obs[1] / mass - table[1].sum()
    return float(mass @ diff**2)


def information(state, small, signs, tab, bit):
    table = joint(state, small)
    channel = tab.sum(2)
    delta = gain(table, channel)
    if len(signs) < 23:
        step = c.step if small else u.step
        for ev in channel:
            nxt = step(state, ev, [*signs, bit])
            delta += (table.sum(0) @ ev) * gain(joint(nxt, small), PROXY)
    return delta


def choose(state, small, signs, curve, style, tabs, bits, pool):
    p = b.mode(state) if small else u.mode(state)
    score = g.value(tabs, p, pool)
    allowed = np.flatnonzero(score >= score.max() - 0.02 - f.EPS)
    if len(allowed) == 1:
        return int(allowed[0])
    info = np.array(
        [information(state, small, signs, tabs[i], bits[i]) for i in allowed]
    )
    tied = allowed[info >= info.max() - f.EPS]
    if len(tied) == 1:
        return int(tied[0])
    objective = d.expected(state, small, signs, curve, tabs, bits, pool)
    return int(tied[f.rank(objective[tied])])


def final_score(stream, small):
    state = c.start() if small else u.start()
    step = c.step if small else u.step
    signs = []
    for row in stream:
        signs.append(row[6])
        state = step(state, row[3].sum(1), signs)
    return float(joint(state, small)[1].sum())


def evaluate(stream, widths, small):
    exact = b.exact(stream)
    approx = c.route(stream, widths)
    left, right = ("value", "valuesame") if small else ("valuecross", "valuefull")
    return [
        (row, {left: app[0], right: ref[0]}, {})
        for row, app, ref in zip(stream, approx, exact, strict=True)
    ]


def validate(seed, k, counts, curves, widths):
    logs = [
        d.collect(seed, k, counts, curves, tag, selector=policy)
        for policy in (choose, d.choose)
        for tag in ("memory", "analytic")
    ]
    sessions = [
        d.crossed(logs[0], widths, True),
        d.crossed(logs[1], widths, False),
        evaluate(logs[2], widths, True),
        evaluate(logs[3], widths, False),
    ]
    predictions = {
        name + suffix: final_score(trace, small)
        for name, trace in zip(("infoR", "infoD", "taskR", "taskD"), logs, strict=True)
        for suffix, small in (("R", True), ("D", False))
    }
    assert all(not row[1].done for trace in logs for row in trace)
    for n, (_, _, diag) in enumerate(sessions[0]):
        for name, p in predictions.items():
            diag[name] = round(1e9 * (p - int(k >= 4)) ** 2) if n == 23 else 0
            diag[name + "hit"] = (
                int((p - 0.5) * (2 * int(k >= 4) - 1) > 1e-12) if n == 23 else 0
            )
        diag.update(
            infochange=int(logs[0][n][2] != logs[2][n][2]),
            fullchange=int(logs[1][n][2] != logs[3][n][2]),
        )
    return g.compare(sessions, ARMS, "analytic", seed, k)


def batch(seed):
    params = d.fit(seed)
    return [validate(seed, k, *params) for k in range(8)]


def study(seeds):
    return {"version": a.version(), "batches": [batch(seed) for seed in seeds]}


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
