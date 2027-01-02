"""Paired probes, realized histories and non-retroactive report edits."""

import json
from collections import Counter
from functools import cache
from random import Random

import rtm_repair_memodaydory_stoneplover as p
from rtm_repair_memodaydory_stoneplover import m, w

SEEDS = range(44701001, 44701005)
FLIPS = (0, 1, 4, 7)
CAUSES = ("E", "M")
ARMS = ("none", "late", *p.OBJECTIVES)


class Tool:
    def __init__(self, c, h, e, meter, fresh):
        self.executor = h if c == "E" else 1
        self.sensor = h if c == "M" else 1
        self.e = e
        self.m = meter
        self.f = fresh

    def execute(self, x):
        self.value = x * self.executor * self.e
        return self.value * self.sensor * self.m

    def clamp(self):
        self.reference = 1
        return self.reference * self.sensor * self.f

    def verify(self):
        return self.value


def case(rng, c, flip, n=5):
    def noise():
        return -1 if rng.randrange(4) == 0 else 1

    h = rng.choice(m.SIGNS)
    events = []
    for t in range(n + 1):
        if t and rng.randrange(8) < flip:
            h = -h
        events.append((rng.choice(m.SIGNS), h, noise(), noise(), noise()))
    return c, tuple(events)


def future(item):
    c, events = item
    x, *args = events[-1]
    tool = Tool(c, *args)
    r = x * tool.execute(x)
    return x * tool.verify(), r


@cache
def decision(s, left, b, mode, r):
    if mode == "none":
        return "N"
    if mode == "late":
        return "V" if left <= 2 else "N"
    return p.choice(s, left, b, mode, r)[0]


def run(item, mode, bad=False):
    c, events = item
    b = 2
    s = m.START
    log = []
    for t, (x, h, e, d, f) in enumerate(events[:-1]):
        tool = Tool(c, h, e, d, f)
        r = tool.execute(x) * x * (-1 if t == 0 and bad else 1)
        a = decision(s, len(events) - 1 - t, b, mode, r)
        o = tool.verify() * x if a == "V" else tool.clamp() if a == "C" else 0
        b -= int(a != "N")
        assert b >= 0
        log.append((r, a, o))
        s = m.step(s, r, a, o)
    return tuple(log), s


def replay(log, flip=1):
    s = m.START
    for event in log:
        s = m.step(s, *event, flip)
    return s


@cache
def predict(s):
    single = tuple(p.sign(w.signal(s, k)) for k in ("write", "report"))
    both = max(
        p.product(m.SIGNS, repeat=2),
        key=lambda pair: sum(m.observe(s, pair[1], "V", pair[0])),
    )
    return single, both, "E" if w.signal(s, "cause") >= 0 else "M"


def toggle(log):
    (r, a, o), *tail = log
    return ((-r, a, o), *tail)


def audit(item):
    log, prior = run(item, "joint", True)
    history = []
    for _ in range(4):
        s = replay(log)
        history.append((log, s, predict(s)))
        log = toggle(log)
    assert history[:2] == history[2:] and history[0][1] == prior
    return history


def metrics(s, truth, c):
    single, both, cause = predict(s)
    return {
        "write": int(single[0] == truth[0]),
        "report": int(single[1] == truth[1]),
        "pair": int(single == truth),
        "joint": int(both == truth),
        "cause": int(cause == c),
    }


def batch(rng, c, flip, n):
    stats = {k: Counter() for k in ARMS}
    edit = Counter()
    for _ in range(n):
        item = case(rng, c, flip)
        trial = {k: run(item, k) for k in ARMS}
        history = audit(item)
        truth = future(item)
        ref = metrics(trial["none"][1], truth, c)
        last = item[1][-1][1] != item[1][-2][1]
        for k, (log, s) in trial.items():
            pred = metrics(s, truth, c)
            t = stats[k]
            t.update(pred)
            t["n"] += 1
            t["switch"] += int(last)
            t["hit_switch"] += int(last) * pred["write"]
            for a in ("V", "C"):
                t[a] += sum(a == z[1] for z in log)
            for key in ("write", "report", "joint"):
                delta = pred[key] - ref[key]
                t[key + "_fix"] += int(delta > 0)
                t[key + "_lost"] += int(delta < 0)
        bad, good = history[:2]
        proper, state = trial["joint"]
        edit["actions"] += int([z[1] for z in bad[0]] != [z[1] for z in proper])
        edit["belief"] += int(state != good[1])
        for key in ("cause", "write", "report", "pair", "joint"):
            old, cur, clean = [
                metrics(v, truth, c)[key] for v in (bad[1], good[1], state)
            ]
            edit[key + "_old"] += old
            edit[key + "_new"] += cur
            edit[key + "_clean"] += clean
            edit[key + "_fix"] += int(cur > old)
            edit[key + "_lost"] += int(cur < old)
        for j, label in enumerate(("single", "both", "cause")):
            edit[label + "_changed"] += int(bad[2][j] != good[2][j])
            edit[label + "_missed"] += int(good[2][j] != predict(state)[j])
    return {"cause": c, "flip": flip, "arms": stats, "edit": edit}


def study(seeds=SEEDS):
    out = []
    for seed in seeds:
        rng = Random(seed)
        out.append(
            {
                "seed": seed,
                "rows": [batch(rng, c, f, 128) for f in FLIPS for c in CAUSES],
            }
        )
    return out


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
