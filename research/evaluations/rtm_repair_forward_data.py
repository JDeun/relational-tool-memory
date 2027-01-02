"""R7369. Two possible forward outputs of one tool under indistinguishable anchors."""

import numpy as np
import rtm_repair_rulefresh_data as old

io, PINS, MODELS, STATES = old.io, old.PINS, old.MODELS, old.STATES
REG = "863cfb722c6fe8518b86232431b0059e8005fd72"
SEEDS = (736901, 736902, 736903)


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-forward-{label}.json"


DEST = file(7369, "data")


def plan(anchors, probes):
    from rtm_repair_ruleprobe_programs import pack, predict

    rules = []
    collisions = []
    for row, options in zip(anchors, probes, strict=True):
        valid = np.flatnonzero(
            np.logical_and.reduce([predict(x) == pack(y) for x, y in row])
        )
        if len(valid) < 2:
            raise ValueError("Anchors must be ambiguous")
        rules.append(valid)
        costs = []
        for x in options:
            k = np.unique(predict(x)[valid], return_counts=True)[1]
            costs.append(k @ k)
        collisions.append(costs)
    cost = np.array(collisions)
    random = np.random.default_rng(736904).integers(4, size=16)
    chosen = np.stack((np.zeros_like(random), random, cost.argmin(1)), axis=1)
    return rules, {
        "anchor": anchors,
        "probes": probes,
        "collision": cost,
        "chosen": chosen,
        "counts": np.array(list(map(len, rules))),
    }


def votes(ids, history, ticket, probe=None, reply=None):
    """Only one tool reply is visible in each run. Bucket by past label compatibility."""
    from rtm_repair_ruleprobe_programs import pack, predict

    if (probe is None) != (reply is None):
        raise ValueError("Missing probe or response")
    code = np.zeros(len(ids), int)
    keep = np.ones(len(ids), bool)
    for (x, y), (x2, y2) in history:
        if x != x2 or y == y2:
            raise ValueError("Bad past alternatives")
        predicted = predict(x)[ids]
        code = 2 * code + (predicted == pack(y))
        keep &= (predicted == pack(y)) | (predicted == pack(y2))
    matrix = np.eye(4, dtype=int)[code[keep]]
    ids = ids[keep]
    if not len(ids):
        raise ValueError("No rule explains past possibilities")
    if probe is not None:
        matrix *= 1 + 3 * (predict(probe)[ids, None] == pack(reply))
    return np.stack(
        [matrix.T @ (predict(x)[ids, None] == [pack(a), pack(b)]) for x, a, b in ticket]
    )


def infer(rules, plan, seen, history, ticket, route, receipt):
    from rtm_repair_ruleprobe_programs import combine

    shuffle = np.random.default_rng(736905).integers(2, size=(16, 2))
    ix = 4 * np.arange(16)[:, None] + np.arange(2) + 2 * shuffle
    slot = route @ np.array([2, 1])
    mass = np.zeros((7, 128, 4, 2), int)
    for s, ids in enumerate(rules):
        past = history[np.stack((ix[s], ix[s] ^ 2), axis=-1)]
        req = ticket[slot == s]
        mass[0, slot == s] = votes(ids, past, req)
        for w, j in np.ndindex(2, 3):
            probe = plan["probes"][s, plan["chosen"][s, j]]
            mass[1 + 3 * w + j, slot == s] = votes(ids, past, req, probe, seen[s, j, w])
    sign = receipt[ix[slot]]
    score = np.stack([[combine(m, sign * h) for h in STATES[:4]] for m in mass])
    return {"mass": mass, "score": score, "observed": seen, "reindex": ix}


def challenge(previous):
    import rtm_repair_forward_tools as t
    from rtm_repair_reliant_kernel import kernel
    from rtm_repair_tagbank_data import panel

    values = t.bank()
    anchors = np.array(
        [
            [(x, t.execute(g, 0, x)) for x in values[g, 2 * l : 2 * l + 2]]
            for g, l in np.ndindex(8, 2)
        ]
    )
    rules, arrays = plan(anchors, t.probes())
    seen = old.archive.observe(arrays["probes"], arrays["chosen"], t.execute)
    data = panel(values[:, 4:], seeds=SEEDS, tools=t)
    route = data["index"][:, :2].copy()
    ticket = np.asarray(
        [
            (x, a, t.execute(g, 1 - side, x))
            for (g, _, side), (x, a) in zip(data["index"], data["example"], strict=True)
        ]
    )
    detail = infer(
        rules, arrays, seen, data["historyExample"], ticket, route, data["receipt"]
    )
    gram, cross = kernel(data["historyExample"], data["example"], route)
    truth = np.array(
        [
            [
                1 if t.execute(g, w, x) == a else -1
                for (g, _), (x, a, _) in zip(route, ticket, strict=True)
            ]
            for w in range(2)
        ],
        np.int8,
    )
    if not np.array_equal(truth[0], -truth[1]):
        raise ValueError("Unpaired worlds")
    data.update(
        description=np.array([[f"{name} = 1", f"{name} = 2"] for name in t.NAMES]),
        intro=np.array(
            [
                "Which value will this tool return? Select 1 or 2 using A or B.",
                "이 도구가 반환할 값은 1번과 2번 중 어느 쪽인가요? A 또는 B로 답하세요.",
            ]
        ),
        context=np.array(["Past candidate outcomes", "과거 출력 후보"]),
        query=np.array([f"`{x}` -> 1. `{a}` / 2. `{b}`:" for x, a, b in ticket]),
    )
    return dict(
        data,
        **arrays,
        **detail,
        ticket=ticket,
        truth=truth,
        gram=gram,
        cross=cross,
        beta=previous["beta"],
        general=previous["general"],
    )


def report():
    previous = io.load(old.DEST, PINS[7354])
    return {
        "run": 7369,
        "registration": REG,
        "sources": [PINS[7354]],
        "seeds": SEEDS,
        "layout": "Paired worlds, one named tool. Two shared anchors and two archived alternatives per past input. Ticket holds x, first candidate, second candidate. Mass channels: none, then fixed/random/active for each response world, respectively. Truth kept out of selection, inference and model capture.",
    }, challenge(previous)


if __name__ == "__main__":
    io.save(DEST, *report())
