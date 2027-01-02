"""POPLAR. Separate action choice from decoding on each controller's own history."""

import json
import sys
from fractions import Fraction as F
from pathlib import Path

import rtm_repair_memodaydory_cypress as cy
import rtm_repair_memodaydory_sycamore as sy
import rtm_repair_memodaydory_yew as yew
import torch

a, e, f = sy.a, sy.e, sy.f
DT = sy.DT
MATRIX = ("matrix", "matrix_exact", "matrix_reset", "matrix_off")
MIXED = ("v_act_pair_ans", "pair_act_v_ans")


def pair_lookup(decisions, indices, z):
    # Use the current visible state. No matching on a different policy's leaf.
    return torch.tensor(
        [
            decisions[k][tuple(row)]
            for k, row in zip(indices.tolist(), z.long().tolist(), strict=True)
        ],
        dtype=torch.long,
    ).unbind(1)


@torch.no_grad()
def branch(stack, params, kind, levels, decisions=None):
    if kind not in (*MATRIX, *MIXED):
        raise ValueError("unknown branch")
    install = torch.arange(len(levels)).repeat_interleave(8)
    ratio = torch.tensor(list(map(float, levels)), dtype=DT)[install]
    n = len(ratio)
    z = torch.tensor(f.ROOTS, dtype=DT).repeat(len(levels), 1)
    tokens = torch.full((n,), 4)
    cache = a.initial(stack, n)
    matrix = kind in MATRIX
    state = (cache, cache) if matrix else cache
    root = torch.arange(n)
    pos = torch.zeros_like(root)
    tree = torch.full((n, 7), -1, dtype=torch.long)
    scores = torch.zeros(n, 7, 9, dtype=DT)
    for depth in range(3):
        write = e.encode(params, z, ratio)
        if matrix:
            if kind == "matrix_off":
                write.zero_()
            h, updated = cy.step(
                stack,
                state,
                tokens,
                write,
                direct=kind == "matrix_exact",
                carry=0 if kind == "matrix_reset" else 0.25,
            )
            logits = h @ params[-2] + params[-1]
            action, answer = a.decisions(logits, z, depth)
        else:
            logits, updated = e.evaluate(params, stack, state, tokens, write, "v")
            action, answer = a.decisions(logits, z, depth)
            select, decode = pair_lookup(decisions, install, z)
            if kind == "v_act_pair_ans":
                answer = decode
            else:
                action = select
        scores[root, pos] = logits
        tree[root, pos] = torch.where(action == 0, answer, action + 3)
        idx = (action > 0).nonzero().flatten().repeat_interleave(2)
        if not len(idx):
            break
        if depth == 2:
            raise ArithmeticError("two checks exhausted")
        signs = torch.tensor([-1.0, 1.0], dtype=DT).repeat(len(idx) // 2)
        z, tokens = a.reveal(z[idx], action[idx], signs)
        state = (
            tuple(a.select(c, idx) for c in updated)
            if matrix
            else a.select(updated, idx)
        )
        root, pos = root[idx], 2 * pos[idx] + 1 + (signs > 0).long()
        ratio, install = ratio[idx], install[idx]
    return [sy.encode_tree(t) for t in tree.reshape(-1, 8, 7).tolist()], scores


def structure(tree):
    return "".join("s" if v in "0123" else v for v in tree)


def mismatch(left, right, actions=False):
    return sum(
        (structure(x) != structure(y)) if actions else (x != y)
        for l, r in zip(left, right, strict=True)
        for x, y in zip(l, r, strict=True)
    )


def compile_one(fit, model):
    if model["device"] != fit["seed"]:
        raise ValueError("unexpected wiring")
    port = fit["port"]
    rates = tuple(map(F, fit["rates"][port]))
    levels = [f.fraction(rates, k, 15) for k in range(16)]
    states = f.marginalize(sy.w.smooth(fit["freq"]))
    decisions = [f.plan(states, q)[0] for q in levels]
    stack = a.t.make(model["seed"])
    params = {
        k: [torch.tensor(t, dtype=DT) for t in model["models"][k]["params"]]
        for k in ("v", "matrix", "direct")
    }
    policies = {"pair": [[sy.tree(d, z) for z in f.ROOTS] for d in decisions]}
    for kind in ("v", "direct"):
        policies[kind] = sy.compile_net(stack, params[kind], kind, levels)[0]
    for kind, base in zip(MIXED, ("v", "pair"), strict=True):
        policies[kind] = branch(stack, params["v"], kind, levels, decisions)[0]
        if mismatch(policies[kind], policies[base], True):
            raise ArithmeticError("changed action path during decoder swap")
    logits = {}
    for kind in MATRIX:
        policies[kind], logits[kind] = branch(stack, params["matrix"], kind, levels)
    count = mismatch(policies["matrix"], policies["matrix_exact"])
    diff = {
        "tree_diff": count,
        "action_diff": mismatch(policies["matrix"], policies["matrix_exact"], True),
        "logits": float((logits["matrix"] - logits["matrix_exact"]).abs().max())
        if not count
        else None,
    }
    return {
        "device": model["device"],
        "seed": model["seed"],
        "port": port,
        "policies": policies,
        "diff": diff,
    }


def score(data):
    hw = yew.maple.wiring(data["device"])
    rows = [yew.condition(hw, r) for r in yew.maple.SIGNS]
    scores = {
        name: [yew.evaluate(row, trees) for row in rows]
        for name, trees in data["policies"].items()
    }
    result = {}
    for q in (F(1, 4), F(3, 4)):
        _, weights = yew.calibration(hw, data["port"], q)
        result[str(q)] = {}
        for name, both in scores.items():
            lo, hi = (yew.expectation(r, weights) for r in both)
            overall = tuple((1 - q) * u + q * v for u, v in zip(lo, hi, strict=True))
            result[str(q)][name] = {
                **yew.metrics(overall),
                "by_r": {"-1": yew.metrics(lo), "1": yew.metrics(hi)},
            }
        for mixed, base in zip(MIXED, ("v", "pair"), strict=True):
            if result[str(q)][mixed]["calls"] != result[str(q)][base]["calls"]:
                raise ArithmeticError("changed number of checks")
    return {**data, "conditions": result}


if __name__ == "__main__":
    a.t.setup()
    fits, models = (json.loads(Path(file).read_text()) for file in sys.argv[1:])
    locked = [compile_one(x, y) for x, y in zip(fits, models, strict=True)]
    print(
        json.dumps(
            [score(z) for z in locked], default=str, sort_keys=True, allow_nan=False
        )
    )
