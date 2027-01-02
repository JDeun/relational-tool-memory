"""Signed dependency learning using executed probes and reversible updates."""

import json
from collections import Counter
from random import Random

import rtm_repair_memodaydory_nightwarbler as p
from rtm_repair_memodaydory_nightwarbler import w

SEEDS = range(43001001, 43001004)
MODES = ("plan", "greedy", "fixed", "even", "ignore")
POOL = [list(w.cases(world)) for world in w.WORLDS]


def counts(events):
    c = Counter(events)
    return tuple((c[k, 0], c[k, 1]) for k in range(4))


def weights(c):
    return tuple((0 if b else 1 << a, 0 if a else 1 << b) for a, b in c)


def replay(events):
    s = p.START
    for action, bit in events:
        s = p.update(s, action, bit)
    return s


def selected(s):
    for j, v in enumerate(x for pair in s for x in pair):
        if 10 * v > 9 * p.evidence(s):
            return 1 + j
    return 0


def diagnose(episodes, mode="plan", error=False):
    s = p.START
    first = 0
    history = []
    for i, c in enumerate(episodes):
        if mode == "fixed":
            j = (0, 0, 0, 0, 1, 1, 1, 2)[i]
        elif mode == "even" or mode == "ignore":
            j = i % 4
        else:
            j = p.value(s, len(episodes) - i, mode == "greedy")[1]
        l, r = w.probe(c, j, i % 2)
        z = l ^ r ^ int(error and i == 0)
        history.append((j, z))
        s = p.update(s, j, z)
        if not first and selected(s):
            first = i + 1
    assert s == weights(counts(history))
    if mode == "ignore":
        return history, p.START, 0
    return history, s, first


def query(c, s):
    j = p.choice(s)
    u = w.Register(*c[:2]).diagnostic(j, 1)
    r = w.Register(*c[2:]).write(1) ^ 1
    return j, u, r


def record(s, obs):
    j, u, r = obs
    margin = sum(
        (a - b) * (-1 if u ^ (k * r) else 1)
        for k, (a, b) in enumerate(s[2 * j : 2 * j + 2])
    )
    return s, margin, p.evidence(s), p.predict(s, j, u, r)


def revision(history, obs):
    tally = [list(x) for x in counts(history)]
    j, z = history[0]
    old = list(history)
    out = []
    for phase in (0, 1, 0, 1):
        if out:
            tally[j][z ^ phase ^ 1] -= 1
            tally[j][z ^ phase] += 1
        old[0] = (j, z ^ phase)
        assert counts(old) == tuple(map(tuple, tally))
        s = weights(tally)
        assert s == replay(old)
        out.append(record(s, obs))
    assert out[0:2] == out[2:4]
    return out


def experiment(seed):
    rng = Random(seed)
    result = []
    for world, possibilities in enumerate(POOL):
        data = {mode: Counter() for mode in MODES}
        edit = Counter()
        for _ in range(256):
            seq = rng.choices(possibilities, k=9)
            truth = seq[-1][2:]
            for mode, counter in data.items():
                _, s, first = diagnose(seq[:-1], mode)
                pred = p.predict(s, *query(seq[-1], s))
                counter["pair"] += int(pred == truth)
                counter["hit"] += sum(a == b for a, b in zip(pred, truth, strict=True))
                idx = selected(s)
                counter[
                    "correct" if idx and idx == world else "false" if idx else "abstain"
                ] += 1
                if first:
                    counter[f"first{first}"] += 1
            events, before, _ = diagnose(seq[:-1], error=True)
            rows = revision(events, query(seq[-1], before))
            utterance = rows[0][-1]
            fixed = rows[1][-1]
            edit["before"] += int(utterance == truth)
            edit["after"] += int(fixed == truth)
            edit["fixed"] += int(utterance != truth and fixed == truth)
            edit["lost"] += int(utterance == truth and fixed != truth)
            edit["belief"] += int(rows[0][0] != rows[1][0])
            edit["different"] += int(utterance != fixed)
            assert [r[-1] != utterance for r in rows] == [
                False,
                utterance != fixed,
                False,
                utterance != fixed,
            ]
        assert all(c["hit"] == 2 * c["pair"] for c in data.values())
        assert edit["fixed"] + edit["lost"] == edit["different"]
        result.append({"world": world, "arms": data, "edits": edit})
    return {"seed": seed, "rows": result}


def study(seeds=SEEDS):
    return [experiment(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
