"""ROCKER. Compare requested verification with a reversed or unrelated instrument."""

import json
import sys

import rtm_repair_memodaydory_keystone as k
import torch
from rtm_repair_memodaydory_caravel import hits, label
from rtm_repair_memodaydory_keystone import b, c, g, m, y


def choose_plan(strategy, pair, index, mode, shift):
    """Consult only those instruments that were ordered using history."""
    answers, actions = strategy.direct
    out = answers[index].clone()
    first = actions[index].clone()
    use = (
        strategy.buy[index]
        if mode == "select"
        else torch.full_like(index, mode == "always", dtype=torch.bool)
    )
    selected = use.nonzero().flatten()
    read = selected if not shift else (selected + 16 * shift) % len(index)
    if mode == "never":
        return (out, first), use
    x, z = pair
    bit = x[read] ^ z[read]
    for outcome, branch in enumerate((strategy.positive, strategy.negative)):
        take = selected[bit == outcome]
        out[take] = branch[0][index[take]]
        first[take] = branch[1][index[take]]
    return (out, first), use


def evaluate(strategy, pair, cases, kind, mode="select", shift=0, reverse=False):
    if reverse:
        # Interchange branches without ever reading a declined instrument.
        strategy = strategy._replace(
            positive=strategy.negative, negative=strategy.positive
        )
    plan, use = choose_plan(strategy, pair, cases.index, mode, shift)
    local = cases._replace(index=torch.arange(len(use)))
    trace = c.trace(plan, local)
    truth = label(cases.target, kind)
    post = (
        hits(trace[:, 0], truth) if kind == "joint" else (trace[:, 0] == truth)[:, None]
    )
    return trace, use, post


FIELDS = (
    "n",
    "H",
    "J",
    "verify",
    "probe",
    "changedProbe",
    "changedAnswer",
    "fixedH",
    "lostH",
    "fixedJ",
    "lostJ",
    "Z",
    "E",
)


def tally(current, control):
    trace, use, post = current
    ref, _, previous = control
    joint = post.all(1)
    old = previous.all(1)
    return torch.stack(
        (
            torch.ones_like(use),
            post.sum(1),
            joint,
            use,
            trace[:, 1] != 0,
            trace[:, 1] != ref[:, 1],
            trace[:, 0] != ref[:, 0],
            (post & ~previous).sum(1),
            (previous & ~post).sum(1),
            joint & ~old,
            old & ~joint,
            trace[:, 1] == 1,
            trace[:, 1] == 2,
        ),
        1,
    )


def report(model):
    seed = model["seed"]
    env = model["env"]
    gen = torch.Generator().manual_seed(seed * 100 + 31)
    grid = y.GRID[3 * env + torch.randint(3, (256,), generator=gen)]
    freq = b.k.counts(y.log(grid, 8, gen))
    predictions = k.estimates(freq, model)
    decisions = {kind: k.plans(predictions, kind) for kind in b.REQUESTS}
    offset = int(torch.randint(1, len(grid), (1,), generator=gen))
    x, z = m.verify(grid, 16, gen)
    pair = x.flatten(), z.flatten()
    cases = c.targets(grid, seed + 10000)
    rows = {}
    for kind, plans in decisions.items():
        data = {}
        for name, plan in plans.items():
            runs = {mode: evaluate(plan, pair, cases, kind, mode) for mode in k.MODES}
            if name in ("matrix", "six", "quadratic", "nonlinear", "omitted", "known"):
                runs.update(
                    shuffle=evaluate(plan, pair, cases, kind, shift=offset),
                    flip=evaluate(plan, pair, cases, kind, reverse=True),
                )
            data[name] = {
                mode: tally(out, runs["never"]).sum(0).tolist()
                for mode, out in runs.items()
            }
        for control in ("literal", "exact"):
            g.require(
                all(data["matrix"][mode] == data[control][mode] for mode in k.MODES),
                "projection",
            )
        rows[kind] = data
    return {"env": env, "initial": model["initial"], "scores": rows}


@torch.inference_mode()
def study(path):
    with open(path) as fp:
        models = json.load(fp)
    return {"seeds": {idx: report(v) for idx, v in models.items()}, "fields": FIELDS}


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(json.dumps(study(sys.argv[1]), sort_keys=True, allow_nan=False))
