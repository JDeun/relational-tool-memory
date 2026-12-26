"""REFRACTION. Buy individual audits before writing; check reversible paired edits."""

import json
import sys

import rtm_repair_memodaydory_shutter as sh
import torch
from rtm_repair_memodaydory_capella import policy, targets, trace
from rtm_repair_memodaydory_caravel import hits, label
from rtm_repair_memodaydory_carina import exchange, pairs
from rtm_repair_memodaydory_shutter import a, b, g, n, y

FIELDS = (
    "n",
    "audit",
    "probe",
    "H",
    "J",
    "fixH",
    "loseH",
    "fixJ",
    "loseJ",
    "versusH",
    "lostToH",
    "versusJ",
    "lostToJ",
    "changeAnswer",
    "changeProbe",
)
MODES = ("never", "split", "single", "disagree", "always")
METHODS = (*a.ARMS, *a.CONTROL)


def deliver(bit, rng):
    errors = torch.rand((len(bit), 3), generator=rng, dtype=g.DT) < 0.125
    common = bit ^ errors[:, 0].long()
    return (common[:, None] ^ errors[:, 1:].long()).sum(1)


def evidence(reply, actual, buy):
    u = a.SIGNAL[reply].clone()
    u[buy] = 1 - 2 * actual[buy].double()
    return u


def gates(model, kind, freq):
    x, e = a.support(freq)
    estimate = y.apply(
        a.design(x, e, "linear"), n.tensor(model["weights"]["linear"])
    ).view(-1, 5, 4)
    return sh.controls(model, freq, {"linear": estimate}, kind)


def run(model, kind, freq, reply, audit, cases, key, decisions, mode, inspect=False):
    # Resolve the audit before model execution. A row sees only its own outcome.
    idx = cases.index
    buy = decisions[key][mode][idx, reply]
    e = evidence(reply, audit, buy)
    rows = freq[idx]
    weights = model["weights"]
    base = key if key == "quadratic" else "linear"
    z = y.apply(a.design(rows, e, base), n.tensor(weights[base]))
    state = {"buy": buy, "signal": e}
    if key in a.TRAIN or key in a.CONTROL:
        theta = n.tensor(weights[key if key in a.TRAIN else "serial"])
        args = a.inputs(g.network(model["seed"]), rows, e)
        if inspect:
            state.update(a.prediction(args, theta, key, True))
            residual = state["correction"]
        else:
            residual = a.prediction(args, theta, key)
        z = z + residual / 4
    response = policy(z, kind)
    # The natural target stays in the scorer, only the chosen probe is read.
    requests = cases._replace(index=torch.arange(len(idx)), target=None)
    path = trace(response, requests)
    state.update({"answer": path[:, 0], "probe": path[:, 1], "score": z})
    return state


def mark(response, truth, kind):
    ans = response["answer"]
    return hits(ans, truth) if kind == "joint" else (ans == truth)[:, None]


def counts(row, old, control, truth, kind):
    post, pre, other = [mark(v, truth, kind) for v in (row, old, control)]
    j, b, z = [v.all(1) for v in (post, pre, other)]
    return torch.stack(
        [
            torch.ones_like(j),
            row["buy"],
            row["probe"] != 0,
            post.sum(1),
            j,
            (post & ~pre).sum(1),
            (pre & ~post).sum(1),
            j & ~b,
            b & ~j,
            (post & ~other).sum(1),
            (other & ~post).sum(1),
            j & ~z,
            z & ~j,
            row["answer"] != old["answer"],
            row["probe"] != old["probe"],
        ],
        1,
    )


def compare(states, mask):
    out = {"eligible": int(mask.sum())}
    for k in states[0]:
        x, y, u, v = [z[k] for z in states]
        g.require(x.equal(u) and y.equal(v), "reversibility " + k)
        changed = (x != y).reshape(len(mask), -1).any(1)
        g.require(not changed[~mask].any(), "untouched " + k)
        out[k] = int(changed.sum())
    return out


def report(model):
    seed, env = model["seed"], model["env"]
    rng = torch.Generator().manual_seed(seed * 100 + 31)
    sigma = torch.randint(3, (256,), generator=rng)
    grid = y.GRID[3 * env + sigma]
    history = y.log(grid, 8, rng)
    x, z = a.m.verify(grid, 16, rng)
    audit = (x ^ z).flatten()
    reply = deliver(audit, rng)
    cases = targets(grid, seed)
    freq = a.k.counts(history)
    pick = pairs(history)
    eligible = pick[0][cases.index]
    scores, edits = {}, {}
    for kind in b.REQUESTS:
        choices = gates(model, kind, freq)
        response = {}
        for key in METHODS:
            response[key] = {
                mode: run(model, kind, freq, reply, audit, cases, key, choices, mode)
                for mode in (MODES if key in a.ARMS else ("split", "never"))
            }
        control = response["serial"]["split"]
        for key in ("exact", "literal"):
            for tag in ("buy", "probe", "answer"):
                g.require(
                    control[tag].equal(response[key]["split"][tag]),
                    "sequential projection",
                )
        truth = label(cases.target, kind)
        scores[kind] = {}
        for key, results in response.items():
            scores[kind][key] = {}
            for mode, row in results.items():
                detail = counts(row, results["never"], control, truth, kind)
                # Paired comparisons by report, context direction and tool polarity.
                sub = {}
                for title, group, size in (
                    ("report", reply, 3),
                    ("sigma", sigma[cases.index], 3),
                    ("polarity", cases.cell, 2),
                ):
                    v = detail.new_zeros(size, len(FIELDS)).index_add_(0, group, detail)
                    g.require(v.sum(0).equal(detail.sum(0)), "strata")
                    sub[title] = v.tolist()
                scores[kind][key][mode] = {"all": detail.sum(0).tolist(), **sub}
        snapshots = []
        past = history
        for i in range(4):
            f = a.k.counts(past)
            if i == 1:
                g.require((freq != f).any(1).equal(pick[0]), "edit scope")
                torch.testing.assert_close(
                    a.k.features(freq)[1], a.k.features(f)[1], rtol=0, atol=0
                )
            states = run(
                model,
                kind,
                f,
                reply,
                audit,
                cases,
                "serial",
                gates(model, kind, f),
                "split",
                True,
            )
            snapshots.append(states)
            past = exchange(past, pick)
        g.require(
            all(v.equal(snapshots[0][k]) for k, v in control.items()), "state path"
        )
        edits[kind] = compare(snapshots, eligible)
    return {"env": env, "initial": model["initial"], "scores": scores, "edits": edits}


@torch.inference_mode()
def study(path):
    with open(path) as fp:
        models = json.load(fp)
    return {"fields": FIELDS, "rows": [report(v) for v in models]}


if __name__ == "__main__":
    a.setup()
    print(json.dumps(study(sys.argv[1]), sort_keys=True, allow_nan=False))
