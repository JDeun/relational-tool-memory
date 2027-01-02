"""Noisy logging followed by one audit independent of the observed values."""

import json
from collections import Counter
from random import Random

import rtm_repair_memodaydory_ternhawk as p
import rtm_repair_memodaydory_warblingfinch as w

SEEDS = range(43201001, 43201005)
POOL = tuple(tuple(w.cases(env)) for env in w.WORLDS)


def instance(rng, world, rate=1):
    order = list(p.SCHEDULE)
    perm = list(range(4))
    rng.shuffle(order)
    rng.shuffle(perm)
    history = []
    clean = []
    j = rng.randrange(8)
    for edge in order:
        k = perm[edge]
        c = rng.choice(POOL[world])
        a, b = w.probe(c, k, rng.randrange(2))
        clean.append(a ^ b)
        z = a ^ b ^ int(rng.randrange(8) < rate)
        history.append((k, z))
    c = rng.choice(POOL[world])
    return tuple(history), (j, clean[j]), c


def observe(c, s):
    j = p.choice(s)
    return j, w.Register(*c[:2]).diagnostic(j, 1), w.Register(*c[2:]).write(1) ^ 1


def audit(history, check, rate):
    before = p.state(history, rate)
    t, z = check
    old = history[t][1]
    exact = p.state(history, rate, check)
    # Updating only two masses by ratio can fail for zero likelihood.
    current = list(before)
    edge = history[t][0]
    for sign in range(2):
        idx = 1 + edge * 2 + sign
        prev = 8 - rate if old == sign else rate
        if prev:
            current[idx] = current[idx] // prev * (8 if z == sign else 0)
        else:
            current[idx] = p.state(history[:t] + history[t + 1 :], rate)[idx] * (
                8 if z == sign else 0
            )
    assert tuple(current) == exact
    return before, exact


def experiment(seed):
    rng = Random(seed)
    rows = []
    for world in range(9):
        arms = {
            k: {v: Counter() for v in ("changed", "confirmed")} for k in (0, 1, 3, 4)
        }
        for _ in range(192):
            h, check, c = instance(rng, world)
            status = "confirmed" if h[check[0]][1] == check[1] else "changed"
            for k, bin in arms.items():
                counts = bin[status]
                b, a = audit(h, check, k)
                obs = observe(c, b)
                seq = [p.state(h, k, q) for q in (None, check, None, check)]
                predictions = [p.answer(s, obs) for s in seq]
                assert seq == [b, a, b, a] and predictions[:2] == predictions[2:]
                utterance, now = predictions[:2]
                before = utterance == c[2:]
                after = now == c[2:]
                counts["n"] += 1
                counts["before"] += int(before)
                counts["after"] += int(after)
                counts["fixed"] += int(after and not before)
                counts["lost"] += int(before and not after)
                counts["disagree"] += int(utterance != now)
                counts["mass"] += int(b != a)
                assert (now[0] == c[2]) == (now[1] == c[3]) == after
        rows.append(arms)
    return {"seed": seed, "rows": rows}


if __name__ == "__main__":
    print(json.dumps([experiment(s) for s in SEEDS], sort_keys=True))
