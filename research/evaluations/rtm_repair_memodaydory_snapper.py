"""SNAPPER. Frozen on-policy learner on new networks, histories and workloads."""

import json

import rtm_repair_memodaydory_mullet as m

t = m.t
SEEDS = range(1936101, 1936109)
TEST = {
    "mixed": (m.TRAIN[0],) * 3 + (m.TRAIN[1],) * 2,
    "middle": (7 / 40,),
    "fast": (13 / 32,),
}


def run(seed):
    stack = t.b.t.make(seed)
    net = stack.nets[1]
    h, k, calls = t.estimate(t.World(seed + 10, 384, 24, m.TRAIN, m.R))
    first = t.World(seed + 20, 128, 20, m.TRAIN, m.R).explore()
    base = m.batch(net, t.ordinary(stack, seed + 70, 128, 20, 16), first, h, k)
    modes = {"internal": True, "output": False}
    starters = {
        name: m.learn(net, [base], seed + 30, name, c) for name, c in modes.items()
    }
    stream = t.World(seed + 40, 128, 20, m.TRAIN, m.R)
    frames = t.ordinary(stack, seed + 80, 128, 20, 16)
    _, selected = m.rollout(
        net, frames, stream, h, k, starters["internal"], "internal", True
    )
    second = m.batch(net, frames, selected, h, k)
    fits = {
        name: m.learn(net, [base, second], seed + 60, name, c, starters[name])
        for name, c in modes.items()
    }
    row = {
        "seed": seed,
        "fit_calls": calls,
        "first": int(first.count_nonzero()),
        "extra": int(selected.count_nonzero()),
        "k": k,
        "rates": h.tolist(),
    }
    for j, (key, rates) in enumerate(TEST.items(), 1):
        env = t.World(seed + 100 * j, 256, 32, rates, m.R)
        obs = t.ordinary(stack, seed + 100 * j + 10, 256, 32, 28)
        result = {}
        for mode in (
            "internal",
            "output",
            "removed",
            "reverse",
            "teacher",
            "greedy",
            "folded",
        ):
            fit = fits.get(mode, fits["internal"])
            result[mode] = m.rollout(net, obs, env, h, k, fit, mode, mode != "output")[
                0
            ]
        result["always"] = t.play(env, None, None, h, k, m.COST, None, "always")
        row[key] = env.grade(result, m.COST)
    return row


def paired(edges):
    return {
        "edges": edges,
        "wins": sum(x > 0 for x in edges),
        "ties": sum(x == 0 for x in edges),
        "min_leave": sum(edges) - max(edges),
    }


def summarize(rows, case):
    v = t.summarize(rows, case)
    deltas = {}
    for name, stats in v["metrics"].items():
        arms = [r[case]["metrics"] for r in rows]
        pair = paired([a["internal"]["net"] - a[name]["net"] for a in arms])
        if pair["min_leave"] != stats["leave_network"]:
            raise ArithmeticError(name)
        deltas[name] = pair
    count = sum(v["metrics"]["internal"][k] for k in ("wins", "losses"))
    if count:
        raise ArithmeticError("self comparison")
    return {**v, "paired": deltas}


if __name__ == "__main__":
    t.b.t.setup()
    rows = [run(seed) for seed in SEEDS]
    print(
        json.dumps(
            {"rows": rows, "summary": {k: summarize(rows, k) for k in TEST}},
            sort_keys=True,
            allow_nan=False,
        )
    )
