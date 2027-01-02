"""Hidden tool populations, online diagnostics and reversible audit logs."""

import json
from collections import Counter
from random import Random

import rtm_repair_memodaydory_woodowl as m

SEEDS = range(43901001, 43901005)
ROBUST = (1, 3, 3, 1)
PR = {
    "mix": m.MIX,
    "robust": ROBUST,
    "independent": m.PRIORS["I"],
    "positive": m.PRIORS["P"],
    "pool": m.PRIORS["O"],
}


class Tool:
    def __init__(self, v):
        self.value = None
        self.v = v

    def execute(self, x, noise, mask):
        self.value = x if noise < 2 + self.v else -x
        return mask * self.value

    def verify(self):
        return self.value


def case(rng, env, n=6):
    if env == "I":
        world = tuple(rng.choices((1, -1, 0), weights=(2, 1, 1), k=4))
    elif env == "O":
        world = (0,) * 4
    else:
        world = tuple((1 if env == "P" else -1) * v for v in rng.choice(m.p.WORLDS))

    def draw():
        return (rng.choice((-1, 1)), rng.randrange(4), rng.choice((-1, 1)))

    potential = tuple(tuple(draw() for _ in range(4)) for _ in range(n + 1))
    targets = tuple(rng.sample(range(4), 2))
    return world, potential, targets


def enroll(item, prior, error=False):
    world, potential, _ = item
    tools = list(map(Tool, world))
    s = m.p.START
    memory = []
    for a, row in enumerate(potential[:-1]):
        k = m.plan(s, len(potential) - 1 - a, prior)[1]
        x, noise, mask = row[k]
        observed = tools[k].execute(x, noise, mask)
        y = tools[k].verify()
        assert y in (-1, 1)
        memory.append((k, x, y, observed))
        s = m.p.update(s, k, (-1 if a == 0 and error else 1) * x * y)
    return tuple(memory), s


def inspect(item):
    w, pair, ids = item
    result = []
    for i in ids:
        tool = Tool(w[i])
        tool.execute(*pair[-1][i])
        result.append(tool.verify())
    return tuple(result)


def answer(item, s, prior):
    _, potential, ids = item
    pred = m.actions(s, prior)
    return tuple(pred[i] * potential[-1][i][0] for i in ids)


def repair(item, prior):
    memory, s = enroll(item, prior, True)
    k, x, y, _ = memory[0]
    original = answer(item, s, prior)
    trace = []
    for edit in (False, True, False, True):
        counts = [list(z) for z in s]
        if edit:
            counts[k][int(x * y == 1)] -= 1
            counts[k][int(x * y == -1)] += 1
        cur = tuple(map(tuple, counts))
        replay = m.p.START
        for step, (idx, a, b, _) in enumerate(memory):
            replay = m.p.update(
                replay, idx, a * b * (-1 if not edit and not step else 1)
            )
        assert replay == cur
        trace.append((cur, m.combine(cur, prior), answer(item, cur, prior)))
    assert trace[:2] == trace[2:] and trace[0][2] == original
    return memory, trace


def experiment(seed):
    rng = Random(seed)
    out = []
    for env in m.KEYS:
        modes = PR | {"oracle": m.PRIORS[env]}
        total = {k: Counter() for k in modes}
        changed = Counter()
        for _ in range(256):
            item = case(rng, env)
            samples = {k: enroll(item, prior) for k, prior in modes.items()}
            pred = {k: answer(item, s, modes[k]) for k, (_, s) in samples.items()}
            history, trace = repair(item, m.MIX)
            truth = inspect(item)
            for mode, stat in total.items():
                stat["checks"] += len(samples[mode][0])
                stat["pair"] += int(pred[mode] == truth)
                for j, i in enumerate(item[2]):
                    sign = str(item[0][i])
                    hit = pred[mode][j] == truth[j]
                    ref = pred["mix"][j] == truth[j]
                    stat["hit"] += int(hit)
                    stat["n" + sign] += 1
                    stat["h" + sign] += int(hit)
                    stat["fix"] += int(hit and not ref)
                    stat["lost"] += int(ref and not hit)
            changed["schedule"] += int(
                [z[0] for z in history] != [z[0] for z in samples["mix"][0]]
            )
            for old, new, y in zip(trace[0][2], trace[1][2], truth, strict=True):
                changed["fix"] += int(old != y and new == y)
                changed["lost"] += int(old == y and new != y)
                changed["before"] += int(old == y)
                changed["after"] += int(new == y)
        out.append({"arms": total, "edit": changed, "env": env})
    return {"seed": seed, "rows": out}


def study(seeds=SEEDS):
    return [experiment(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
