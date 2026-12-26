"""WOODCOCK. Prospective scalar replay on independent switching populations."""

import json
import random
from typing import NamedTuple

M = 49 / 64
R = 13 / 16
FEE = 1 / 64
H = 1 / 256
N = 768
COUNT = 32
POLICIES = ("explore", "greedy", "positive", "neutral")


class Observation(NamedTuple):
    plus: float
    minus: float
    a: int
    b: int
    previous_agree: bool


def generate(rng, p):
    def sign(w):
        return 1 if rng.random() < w else -1

    theta = sign(p)
    truth = 1
    plus = minus = 1.0
    agree = False
    for i in range(9):
        prev = truth
        truth = sign(0.5)
        strong = truth * sign((1 + R) / 2)
        weak = sign(0.5)
        a, b = (strong, weak) if theta * prev == 1 else (weak, strong)
        if i < 8:
            agree = a == b
            plus = R * (a if agree else a * plus)
            minus = R * (a if agree else -a * minus)
    # One isolated forced +1 intervention. Only expose paid replies.
    y = sign(0.5)
    e = theta * (y * sign((1 + R) / 2) - sign(0.5)) * y // 2
    return Observation(plus, minus, a, b, agree), (None, prev, e), truth


def select(obs, p, forced):
    if obs.a == obs.b:
        return 0
    if forced and obs.previous_agree:
        return 2
    bias = abs(2 * p - 1)
    current = abs(p * obs.plus - (1 - p) * obs.minus)
    verify = max(current, bias)
    probe = (
        current / 2
        + sum(
            abs(p * (1 + e * R) * obs.plus - (1 - p) * (1 - e * R) * obs.minus)
            for e in (-1, 1)
        )
        / 4
    )
    values = [R * current / 2, R * verify / 2 - FEE, R * probe / 2 - FEE]
    return max(range(3), key=lambda i: round(values[i], 12))


def update(obs, q, p, act, reply):
    # Multipliers common to both wirings cancel in the likelihood ratio.
    a, b = obs.plus, obs.minus
    if act == 1:
        pos, neg = 1 + reply * a, 1 + reply * b
        a = b = reply
    elif act == 2:
        pos, neg = 1 + reply * R, 1 - reply * R
    else:
        pos = neg = 1
    margin = obs.a if obs.a == obs.b else obs.a * (p * pos * a - (1 - p) * neg * b)
    w = q * (M * pos + (1 - M) * neg)
    v = (1 - q) * ((1 - M) * pos + M * neg)
    return (1 if margin >= 0 else -1), H + (1 - 2 * H) * w / (w + v)


def stream(seed, period):
    rng = random.Random(seed)
    belief = dict.fromkeys(POLICIES, 15 / 16)
    totals = {mode: [0, 0, 0] for mode in POLICIES}
    for i in range(N):
        phase = period and (i // period) % 2
        obs, responses, y = generate(rng, 1 - M if phase else M)
        for mode in POLICIES:
            q = belief[mode]
            p = {"positive": M, "neutral": 0.5}.get(mode, M * q + (1 - M) * (1 - q))
            act = select(obs, p, mode == "explore")
            pred, belief[mode] = update(obs, q, p, act, responses[act])
            totals[mode][0] += int(pred == y)
            if act:
                totals[mode][act] += 1
    return totals


def net(count):
    good, check, probe = count
    return good - FEE * (check + probe)


def aggregate(rows):
    out = {}
    for k in POLICIES:
        z = [row[k] for row in rows]
        gap = [net(row["explore"]) - net(row[k]) for row in rows]
        total = [sum(column) for column in zip(*z, strict=True)]
        out[k] = {
            "hits": total[0],
            "check": total[1],
            "probe": total[2],
            "net": net(total) / (len(rows) * N),
            "win": sum(g > 0 for g in gap),
            "tie": gap.count(0),
            "loss": sum(g < 0 for g in gap),
            "min_leave_stream": sum(gap) - max(gap),
            "max_leave_stream": sum(gap) - min(gap),
            "gain": sum(gap),
        }
    return out


def run(seed, period):
    rows = [stream(seed + i, period) for i in range(COUNT)]
    return {"seed": seed, "rows": rows, "summary": aggregate(rows)}


if __name__ == "__main__":
    print(
        json.dumps(
            {p: run(1883100 + 100 * i, p) for i, p in enumerate((0, 256, 16))},
            sort_keys=True,
        )
    )
