"""AUKLET. Update population trust from selected checks without target feedback."""

import json
import math
from typing import NamedTuple

import rtm_repair_memodaydory_swiftlet as s
import torch

h, t, g, DT = s.h, s.t, s.g, s.DT
SEEDS = range(1881101, 1881105)
BLOCK = 512
T = 7
R = 0.75
COST = 1 / 64
MODES = (
    "explore",
    "greedy",
    "accumulate",
    "positive",
    "neutral",
    "direct",
    "direct_greedy",
)


class World(NamedTuple):
    words: torch.Tensor
    check: object
    label: torch.Tensor
    group: torch.Tensor


def world(seed, size=BLOCK):
    rng = torch.Generator().manual_seed(seed)
    n = 4 * size

    def r(a, b):
        return torch.randint(a, (n, b), generator=rng)

    groups = torch.tensor([1, -1, -1, 1]).repeat_interleave(size)
    theta = 2 * (r(4, 1) < (2 + groups[:, None])).long() - 1
    y = r(2, T) * 2 - 1
    before = torch.cat((torch.ones_like(theta), y[:, :-1]), 1)
    reliable = y * (1 - 2 * (r(8, T) == 0).long())
    coin = r(2, T) * 2 - 1
    left = torch.where(before == theta, reliable, coin)
    right = torch.where(before == theta, coin, reliable)
    ids = 12 + 2 * (left > 0).long() + (right > 0).long()
    words = torch.cat((16 + r(16, 1), torch.full_like(theta, 5), ids), 1)
    # Independent potential clone experiment; only its requested response is returned.
    clone_y = r(2, 1) * 2 - 1
    strong = clone_y * (1 - 2 * (r(8, 1) == 0).long())
    other = r(2, 1) * 2 - 1
    e = (theta * (strong - other) * clone_y // 2)[:, 0].tolist()
    prev = y[:, -2].tolist()

    def check(i, act):
        if act == 1:
            return prev[i]
        if act == 2:
            return e[i]
        raise ValueError("invalid request")

    return World(words, check, y[:, -1], groups)


def mass(p, prev, now, z):
    # Signed probability masses by possible response, plus response likelihoods.
    a, b = prev
    mid, dif = z
    none = p * now[0] + (1 - p) * now[1]
    previous = {}
    for y in (-1, 1):
        pos = p * (1 + y * a) / 2
        neg = (1 - p) * (1 + y * b) / 2
        previous[y] = (pos * (mid + y * dif) + neg * (mid - y * dif), pos + neg)
    clone = {}
    for e in (-1, 0, 1):
        pos = p * (1 + e * R) / (4 if e else 2)
        neg = (1 - p) * (1 - e * R) / (4 if e else 2)
        clone[e] = (pos * now[0] + neg * now[1], pos + neg)
    return [{0: (none, 1.0)}, previous, clone]


def action(table, force):
    if force:
        return 2
    values = [
        round((1 + sum(abs(x[0]) for x in row.values())) / 2 - COST * (j > 0), 10)
        for j, row in enumerate(table)
    ]
    return max(range(3), key=values.__getitem__)


def learn(log_odds, plus, minus, hazard):
    updated = log_odds + math.log(plus / minus)
    if not hazard:
        return updated
    prob = hazard + (1 - 2 * hazard) * sigmoid(updated)
    return math.log(prob / (1 - prob))


def sigmoid(x):
    e = math.exp(-abs(x))
    return 1 / (1 + e) if x >= 0 else e / (1 + e)


def plan(states, codes, check, mode):
    adaptive = mode not in ("positive", "neutral")
    hazard = 0 if mode == "accumulate" else 1 / 256
    belief = math.log(15)
    rows = []
    for i, (history, z) in enumerate(zip(states, codes, strict=True)):
        q = (
            sigmoid(belief)
            if adaptive
            else float(mode == "positive") + 0.5 * float(mode == "neutral")
        )
        p = 0.25 + 0.5 * q
        prev, now = history[-2:]
        table = mass(p, prev, now, z)
        # |m_prev|=R on both branches after an agreement.
        forced = (
            mode in ("explore", "direct")
            and abs(z[1]) > 0.5
            and abs(abs(prev[0]) - R) < 1e-9
        )
        act = action(table, forced)
        e = check(i, act) if act else 0
        score = table[act][e][0]
        rows.append((1 if score >= -1e-10 else -1, act, q))
        if adaptive:
            plus, minus = (mass(v, prev, now, z)[act][e][1] for v in (0.75, 0.25))
            belief = learn(belief, plus, minus, hazard)
    return torch.tensor(rows, dtype=DT)


def predict(stack, words, check):
    # Public four-symbol codebook. No fitted wiring or label used here.
    embed = stack.ctx.net.w["model.embed_tokens.weight"][12:16]
    target = torch.tensor([[-1, 0], [0, -1], [0, 1], [1, 0]], dtype=DT)
    model = s.Model(R, 0.5, torch.linalg.pinv(embed) @ target)
    tape = h.capture(stack, words)
    x, z = s.process(stack, model, tape, True)
    y, _ = s.process(stack, model, tape, False)
    values = x.tolist()
    direct = y.tolist()
    codes = z.tolist()
    result = {
        mode: plan(direct if mode.startswith("direct") else values, codes, check, mode)
        for mode in MODES
    }
    return result, float((x - y).abs().max())


def score(results, label, group):
    main = results["explore"]
    good = main[:, 0] == label
    cost = main[:, 1].sign()
    out = {}
    for name, values in results.items():
        baseline = results["greedy"] if name == "direct_greedy" else main
        pred, act, p = values.T
        right = pred == label
        gain = 64 * (good.long() - right.long()) - cost + act.sign()
        out[name] = {
            "n": len(label),
            "hits": int(right.sum()),
            "fixed": int((good & ~right).sum()),
            "lost": int((~good & right).sum()),
            "units": int(gain.sum()),
            "prior": int((act == 1).sum()),
            "clone": int((act == 2).sum()),
            "group_hits": int(((2 * p - 1) * group > 1e-10).sum()),
            "decision_diff": int((pred != baseline[:, 0]).sum()),
            "action_diff": int((act != baseline[:, 1]).sum()),
            "belief_error": float((p - baseline[:, 2]).abs().max()),
        }
    return out


def run(seed):
    stack = t.make(seed)
    data = world(seed + 20)
    pred, err = predict(stack, data.words, data.check)
    tests = {
        "all": slice(None),
        "negative": slice(BLOCK, 3 * BLOCK),
        **{str(i): slice(BLOCK * i, BLOCK * (i + 1)) for i in range(4)},
    }
    return {
        "seed": seed,
        "error": err,
        "rows": {
            key: score(
                {k: v[sl] for k, v in pred.items()}, data.label[sl], data.group[sl]
            )
            for key, sl in tests.items()
        },
    }


def summary(rows):
    out = {}
    for mode in MODES:
        records = [r[mode] for r in rows]
        s = {j: sum(r[j] for r in records) for j in records[0] if j != "belief_error"}
        s.update(
            net=(s["hits"] - COST * (s["prior"] + s["clone"])) / s["n"],
            leave_one_net=(s["units"] - max(r["units"] for r in records)) / 64,
            belief_error=max(r["belief_error"] for r in records),
        )
        out[mode] = s
    return out


if __name__ == "__main__":
    t.setup()
    rows = [run(seed) for seed in SEEDS]
    print(
        json.dumps(
            {
                "rows": rows,
                "max_error": max(z["error"] for z in rows),
                "summary": {
                    k: summary([v["rows"][k] for v in rows]) for k in rows[0]["rows"]
                },
            },
            allow_nan=False,
            sort_keys=True,
        )
    )
