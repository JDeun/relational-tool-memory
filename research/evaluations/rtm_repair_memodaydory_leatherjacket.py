"""LEATHERJACKET. Infer a joint fault prior without seeing hidden labels."""

import json
from itertools import product
from typing import NamedTuple

import numpy as np

SIGNS = (-1, 1)
TRIPLES = np.array(list(product(SIGNS, repeat=3)))
PAST, F, D0, D1 = np.array(list(product(SIGNS, repeat=4))).T
CURRENT = PAST * F
CHANNEL = np.stack([PAST * D0, PAST * D1, CURRENT * D0, CURRENT * D1, D0, D1], axis=1)
ARCHIVE = (0, 1, 2, 4)
BLIND = (0, 1, 2, 3)
CONTEXT = (0, 0, 1, 2)
ACTIONS = (2, 3, 4, 5)
HISTORIES = np.array(list(product(SIGNS, repeat=4)))
REVERSE = np.arange(8).reshape(2, 4)[:, ::-1].ravel()
EPS = 1e-12
BASELINES = ("independent", "blind", "uniform", "fixed")
CATEGORIES = ("all", "both_devices", "flip_and_first", "unchanged", "changed")


def schedule(base, count=12):
    return [
        {
            "prior": i,
            **{
                tag: {
                    "archive": i + offset,
                    "training_noise": i + offset + 1,
                    "test": i + offset + 2,
                    "noise": i + offset + 3,
                    "follow": i + offset + 4,
                }
                for tag, offset in (("base", 1), ("mirror", 11))
            },
        }
        for i in range(base, base + 50 * count, 50)
    ]


def draw(p, n, seed):
    g = np.random.default_rng(seed)
    return 8 * g.integers(2, size=n) + g.choice(8, n, p=p)


def noise(seed, shape):
    return 1 - 2 * (np.random.default_rng(seed).integers(8, size=shape) == 0)


def code(history):
    return (history > 0).astype(int) @ np.array([8, 4, 2, 1])


def likelihood(history, commands):
    match = history[:, None, :] == CHANNEL[None, :, commands]
    return np.prod(np.where(match, 7, 1), axis=2)


def normalize(w):
    return w / w.sum(axis=-1, keepdims=True)


def independent(p):
    rates = p @ (TRIPLES > 0)
    return np.prod(np.where(TRIPLES > 0, rates, 1 - rates), axis=1)


def fit(commands, observed, separate=False):
    table = likelihood(HISTORIES, commands)
    training = table[:, :8] + table[:, 8:]
    counts = np.bincount(code(observed), minlength=16)
    p = np.ones(8) / 8
    for _ in range(48):
        p = normalize(1 + counts @ normalize(p * training))
        if separate:
            p = independent(p)
    if commands == BLIND and not np.allclose(p, p[REVERSE], atol=EPS, rtol=0):
        raise ArithmeticError("unobserved reference leaked")
    return p


def top(x):
    return (x >= x.max(axis=-1, keepdims=True) - EPS).argmax(axis=-1)


def stop(belief):
    pos = belief @ (CURRENT > 0)
    utility = np.stack((np.full_like(pos, 0.75), pos, 1 - pos), axis=-1)
    choice = top(utility)
    return np.array([0, 1, -1])[choice], utility.max(axis=-1)


class Decision(NamedTuple):
    command: np.ndarray
    answer: np.ndarray
    change: np.ndarray
    confidence: np.ndarray


def decide(belief, allowed=ACTIONS):
    # The observation itself is not provided here. Integrate both signs.
    _, base = stop(belief)
    options = [base]
    for cmd in allowed:
        value = 0
        for sign in SIGNS:
            joint = belief * (4 + 3 * sign * CHANNEL[:, cmd]) / 8
            value += joint.sum(axis=1) * stop(normalize(joint))[1]
        options.append(value - 1 / 32)
    return np.array([-1, *allowed])[top(np.stack(options, axis=1))]


def update(belief, action, y):
    factors = np.where(
        (action < 0)[:, None], 1, 4 + 3 * y[:, None] * CHANNEL[:, action].T
    )
    return normalize(belief * factors)


class Device:
    def __init__(self, ids, seed):
        self.ids = ids
        self.errors = noise(seed, (len(ids), 4))
        self.asked = False

    def ask(self, action):
        if self.asked or not np.isin(action, [-1, *ACTIONS]).all():
            raise ValueError("command budget")
        self.asked = True
        used = action >= 0
        output = np.zeros(len(action), dtype=int)
        output[used] = (
            CHANNEL[self.ids[used], action[used]] * self.errors[used, action[used] - 2]
        )
        return output


def finish(belief, cmd):
    answer, _ = stop(belief)
    return Decision(cmd, answer, np.where(belief @ F < -EPS, -1, 1), belief @ CURRENT)


def commit(prior, x, device, allowed=ACTIONS):
    p = np.tile(prior, 2) / 2
    # Compile the 16 possible contexts and their selected continuations.
    table = normalize(likelihood(HISTORIES, CONTEXT) * p)
    policy = decide(table, allowed)
    h = code(x)
    commands = policy[h]
    follow = [finish(update(table, policy, np.full(16, y)), policy) for y in SIGNS]
    # Also choose on the expanded posterior before observing the selected test.
    weights = np.broadcast_to(p, (len(x), 16)).copy()
    for j, c in enumerate(CONTEXT):
        weights *= 4 + 3 * x[:, j, None] * CHANNEL[:, c]
    active = normalize(weights)
    direct = decide(active, allowed)
    if not np.array_equal(commands, direct):
        raise ArithmeticError("command drift")
    y = device.ask(commands)
    check = finish(update(active, direct, y), direct)
    for k, expected in enumerate(check):
        got = np.where(y > 0, follow[1][k][h], follow[0][k][h])
        if not np.allclose(got, expected, atol=EPS, rtol=0):
            raise ArithmeticError("response lookup drift")
    return check


def grade(ids, decisions):
    masks = dict(
        zip(
            CATEGORIES,
            (
                np.ones(len(ids), bool),
                (D0[ids] < 0) & (D1[ids] < 0),
                (F[ids] < 0) & (D0[ids] < 0),
                F[ids] > 0,
                F[ids] < 0,
            ),
            strict=True,
        )
    )
    target = CURRENT[ids]
    primary = decisions["joint"].answer == target
    result = {}
    for name, v in decisions.items():
        hit = v.answer == target
        skip = v.answer == 0
        tests = v.command >= 0
        measures = {
            "tools": np.ones_like(hit),
            "hit": hit,
            "wrong": v.answer == -target,
            "abstain": skip,
            "probes": tests,
            "reference": v.command >= 4,
            "transition": v.change == F[ids],
            "net32": 32 * hit + 24 * skip - tests,
            "fixed": primary & ~hit,
            "lost": ~primary & hit,
        }
        result[name] = {
            k: {t: int(values[mask].sum()) for t, values in measures.items()}
            for k, mask in masks.items()
        }
    return result


def run(p, seeds, n_train, n_test):
    hidden = draw(p, n_train, seeds["archive"])
    e = noise(seeds["training_noise"], (n_train, 6))
    observed = CHANNEL[hidden][:, ARCHIVE] * e[:, ARCHIVE]
    joint = fit(ARCHIVE, observed)
    priors = {
        "joint": joint,
        "tool_only": joint,
        "stop": joint,
        "blind": fit(BLIND, CHANNEL[hidden][:, BLIND] * e[:, BLIND]),
        "independent": fit(ARCHIVE, observed, True),
        "uniform": np.ones(8) / 8,
        "fixed": np.prod(np.where(TRIPLES < 0, 0.25, 0.75), axis=1),
        "oracle": p,
    }
    ids = draw(p, n_test, seeds["test"])
    x = CHANNEL[ids][:, CONTEXT] * noise(seeds["noise"], (n_test, 4))
    decisions = {
        k: commit(
            pr,
            x,
            Device(ids, seeds["follow"]),
            {"tool_only": ACTIONS[:2], "stop": ()}.get(k, ACTIONS),
        )
        for k, pr in priors.items()
    }
    return {
        "metrics": grade(ids, decisions),
        "priors": {k: v.tolist() for k, v in priors.items()},
    }


def pair(env, weights, n_train, n_test):
    p = normalize(np.random.default_rng(env["prior"]).permutation(weights))
    return {
        "seeds": env,
        "base": run(p, env["base"], n_train, n_test),
        "mirror": run(p[REVERSE], env["mirror"], n_train, n_test),
    }


def aggregate(rows, group):
    result = {}
    for name in rows[0]["base"]["metrics"]:

        def entries(row, k):
            return [row[arm]["metrics"][k][group] for arm in ("base", "mirror")]

        records = [d for row in rows for d in entries(row, name)]
        totals = {m: sum(d[m] for d in records) for m in records[0]}
        gaps = [
            sum(t["net32"] for t in entries(row, "joint"))
            - sum(t["net32"] for t in entries(row, name))
            for row in rows
        ]
        totals.update(
            gap32=sum(gaps),
            loo32=sum(gaps) - max(gaps),
            pair_wins=sum(z > 0 for z in gaps),
        )
        if totals["hit"] + totals["wrong"] + totals["abstain"] != totals["tools"]:
            raise ArithmeticError("classification")
        result[name] = totals
    return result


def report(base, weights, n_train, n_test):
    rows = [pair(env, weights, n_train, n_test) for env in schedule(base)]
    summary = {k: aggregate(rows, k) for k in CATEGORIES}
    g = summary["all"]
    return {
        "rows": rows,
        "summary": summary,
        "passes": all(min(g[k]["gap32"], g[k]["loo32"]) > 0 for k in BASELINES),
        "note": "Net, paired gap and leave-one-pair-out minimum are in 1/32 units. Gaps, fixed, lost and pair wins favor joint. All grade cells compare trajectories after committing. Both_devices and flip_and_first overlap. The command and answer lookup is checked against all sixteen states on each actual history.",
    }


if __name__ == "__main__":
    print(
        json.dumps(
            report(2803001, [1, 2, 3, 4, 6, 10, 20, 50], 512, 512),
            sort_keys=True,
            allow_nan=False,
        )
    )
