"""Choose one request in each simultaneous slot without seeing any future result."""

import json

import numpy as np
import rtm_repair_memodaydory_fieldskua as a

c, m = a.c, a.m
SEEDS = range(73901001, 73901011)
EFFECT = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1]], float)


def values(belief, strength, arrival, goal):
    # B x slots x mechanisms. These are masses, not conditional means.
    prob = belief.sum(2)[:, None, :]
    sign = (belief @ a.SIGN).transpose(0, 2, 1)

    def value(mass, signed):
        if goal == "cause":
            return mass.max(-1)
        assert goal == "output"
        return np.abs(signed @ EFFECT.T).mean(-1)

    base = value(prob, sign)
    choices = []
    for j, v in enumerate(
        ([strength[0]] * 3, [strength[1], 0, 0], [0, strength[1], 0])
    ):
        rate = np.array(v)
        score = (
            value(prob + rate * sign, sign + rate * prob)
            + value(prob - rate * sign, sign - rate * prob)
        ) / 2
        choices.append((score - base) * (arrival if j == 0 else 1))
    return np.stack(choices, 2)


def choose(log, param, arrival, i, goal):
    if i == 0:
        state = np.broadcast_to(param[0] / 3, (len(log.action), 3, 16))
    else:
        state = a.forward(param, m.evidence(log)[:, :i])[0]
    return values(state, param[2], arrival[i], goal).round(12).argmax(2)


def policy(w, param, arrival, goal):
    action = np.zeros_like(w.action)
    if goal == "pair":
        return action
    if goal == "random":
        return w.action.copy()
    seq = np.arange(c.T)[None, :, None]
    slot = np.arange(4)
    if goal == "cycle":
        return action + np.array([0, 0, 1, 2])[(seq + slot) % 4]
    if goal == "block":
        return action + np.where(seq < 4, 0, 1 + (seq + slot) % 2)
    for i in range(c.T):
        log = c.record(w, action, cut=i)
        action[:, i] = choose(log, param, arrival, i, goal)
    return action


def train(rng):
    w = c.draw(rng, 512)
    log = c.record(w)
    eligible = (log.action == 0).sum((0, 2))
    arrival = ((log.action == 0) & (log.arrived > 0)).sum((0, 2)) / eligible
    return a.fit(m.evidence(log)), arrival


def assess(w, param, arrival):
    priors = {"blind": np.zeros_like(w.task)}
    mechs = {}
    cost = {}
    for k in ("pair", "random", "cycle", "block", "cause", "output"):
        action = policy(w, param, arrival, k)
        log = c.record(w, action)
        hist = m.evidence(log)
        priors[k], mechs[k] = a.read(param, a.forward(param, hist)[0], w.task)
        cost[k] = np.bincount(action.ravel(), minlength=4).tolist() + [
            int(((log.arrived > 0) & (action == 0)).sum())
        ]
        assert sum(cost[k][:4]) == len(w.task) * 4 * c.T
    return {
        "scores": m.grade(w.task, c.query(w), priors, "pair"),
        "cause": a.identify(mechs, w.direction),
        "cost": cost,
    }


def trial(seed):
    rng = np.random.default_rng(seed)
    param, arrival = train(rng)
    return {
        "env": [assess(c.draw(rng, 128, i), param, arrival) for i in range(len(c.TEST))]
    }


def study(seeds=SEEDS):
    return [trial(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
