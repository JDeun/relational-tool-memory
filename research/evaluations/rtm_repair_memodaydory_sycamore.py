"""SYCAMORE. Compile each causal controller before opening any future trial."""

import json
import sys
from fractions import Fraction as F
from pathlib import Path

import rtm_repair_memodaydory_elm as e
import rtm_repair_memodaydory_fir as f
import rtm_repair_memodaydory_willow as w
import torch

a = e.ash
DT = e.DT
NETS = (
    "v",
    "q",
    "direct",
    "output",
    "v_exact",
    "q_exact",
    "v_off",
    "v_negative",
    "v_neutral",
    "v_swap",
    "v_reset",
)


def encode_tree(values):
    return ["".join("." if x < 0 else str(x) for x in row) for row in values]


@torch.no_grad()
def compile_net(stack, params, kind, levels):
    model = kind.split("_")[0]
    exact = kind.endswith("_exact")
    ratio = torch.tensor(list(map(float, levels)), dtype=DT).repeat_interleave(8)
    if kind == "v_neutral":
        ratio.fill_(0.5)
    if kind == "v_swap":
        ratio = 1 - ratio
    count = len(ratio)
    z = torch.tensor(f.ROOTS, dtype=DT).repeat(len(levels), 1)
    tokens = torch.full((count,), 4)
    state = a.initial(stack, count)
    root = torch.arange(count)
    pos = torch.zeros(count, dtype=torch.long)
    trees = torch.full((count, 7), -1, dtype=torch.long)
    logits = torch.zeros(count, 7, 9, dtype=DT)
    memory = torch.zeros(count, 7, 24, dtype=DT)
    for depth in range(3):
        patch = e.encode(params, z, ratio)
        if kind == "v_off":
            patch.zero_()
        if kind == "v_negative":
            patch.neg_()
        score, updated = e.evaluate(params, stack, state, tokens, patch, model, exact)
        if kind == "v_reset":
            _, updated = e.evaluate(params, stack, state, tokens, patch * 0, model)
        action, answer = a.decisions(score, z, depth)
        trees[root, pos] = torch.where(action == 0, answer, action + 3)
        logits[root, pos] = score
        memory[root, pos] = updated[-1].state.flatten(1)
        idx = (action > 0).nonzero().flatten().repeat_interleave(2)
        if not len(idx):
            break
        signs = torch.tensor([-1.0, 1.0], dtype=DT).repeat(len(idx) // 2)
        z, tokens = a.reveal(z[idx], action[idx], signs)
        state = a.select(updated, idx)
        root, pos, ratio = root[idx], 2 * pos[idx] + 1 + (signs > 0).long(), ratio[idx]
    return [encode_tree(t) for t in trees.reshape(-1, 8, 7).tolist()], logits, memory


def tree(decisions, z, plan=None):
    values = [-1] * 7

    def node(state, j, remaining):
        action, answer = decisions[state]
        if remaining is not None:
            action = 1 + remaining[0] if remaining else 0
        values[j] = action + 3 if action else answer
        if action:
            for offset, s in enumerate(f.SIGNS):
                node(
                    f.observe(state, action - 1, s),
                    2 * j + 1 + offset,
                    None if remaining is None else remaining[1:],
                )

    node(z, 0, plan)
    return encode_tree([values])[0]


def empirical(weights, q, all_modes=False):
    decisions, _, _, fixed, context, _ = f.plan(weights, q)
    result = {"adaptive": [tree(decisions, z) for z in f.ROOTS]}
    if all_modes:
        for k, p in (("none", ()), ("fixed", fixed), ("context", None)):
            result[k] = [
                tree(decisions, z, context[z] if p is None else p) for z in f.ROOTS
            ]
    return result


def tables(fit, levels):
    pair = f.marginalize(w.smooth(fit["freq"]))
    joint = f.marginalize(f.smooth(fit["freq"], False))
    independent = f.marginalize(f.smooth(fit["freq"], True))
    records = []
    for q in levels:
        branches = empirical(pair, q, True)
        branches["pair"] = branches.pop("adaptive")
        for label, states, q0 in (
            ("pair_neutral", pair, F(1, 2)),
            ("pair_swap", pair, 1 - q),
            ("joint_table", joint, q),
            ("independent", independent, q),
        ):
            branches[label] = empirical(states, q0)["adaptive"]
        records.append(branches)
    return {k: [r[k] for r in records] for k in records[0]}


def compile_one(model, fit):
    if model["device"] != fit["seed"]:
        raise ValueError("device mismatch")
    port = fit["port"]
    rates = tuple(map(F, fit["rates"][port]))
    levels = [f.fraction(rates, k, 15) for k in range(16)]
    policies = tables(fit, levels)
    stack = a.t.make(model["seed"])
    runs = {}
    for key in NETS:
        params = [
            torch.tensor(v, dtype=DT)
            for v in model["models"][key.split("_")[0]]["params"]
        ]
        runs[key] = compile_net(stack, params, key, levels)
        policies[key] = runs[key][0]
    diff = {}
    for key in ("v", "q"):
        alt = key + "_exact"
        left, right = runs[key], runs[alt]
        diff[key] = {
            "tree_diff": sum(
                x != y
                for l, r in zip(left[0], right[0], strict=True)
                for x, y in zip(l, r, strict=True)
            ),
            "logits": float((left[1] - right[1]).abs().max()),
            "state": float((left[2] - right[2]).abs().max()),
        }
    return {
        "device": model["device"],
        "port": port,
        "levels": list(map(str, levels)),
        "policies": policies,
        "diff": diff,
    }


if __name__ == "__main__":
    a.t.setup()
    m, fit = (json.loads(Path(z).read_text()) for z in sys.argv[1:])
    print(
        json.dumps(
            [compile_one(x, y) for x, y in zip(m, fit, strict=True)],
            sort_keys=True,
            allow_nan=False,
        )
    )
