"""CORNEA. Hold out a tool environment, then score fresh reports and reversible edits."""

import json
import sys

import rtm_repair_memodaydory_pupil as p
import rtm_repair_memodaydory_refraction as f
import torch
from rtm_repair_memodaydory_capella import policy, targets, trace
from rtm_repair_memodaydory_pupil import a, b, d, g, n, r, sh, y


def decisions(model, freq, values, kind):
    z = d.features(freq, values["quadratic"], kind)
    masks = {}
    for key in (*r.ARMS, *r.CONTROL):
        k = key if key in r.ARMS else "bounded"
        select = model["selection"][kind][k]
        gates = p.options(p.mask(z, n.tensor(model["gates"][kind][k])))
        gates["permitted"] = gates["learned" if select["allow"] else "never"]
        masks[key] = gates
    return masks


def final_key(model, k, kind):
    check = k if k in r.ARMS else "bounded"
    return k if model["selection"][kind][check]["keep"] else "quadratic"


def expected(model, items):
    freq, prob, _ = n.distribution(model["env"], items)
    truth, mass = sh.theory(freq, model["env"])["known"]
    pred = p.estimates(model, freq, True)
    scores = {}
    for kind in b.REQUESTS:
        masks = decisions(model, freq, pred, kind)
        out = {}
        for key, q in pred.items():
            plan = d.policy(q, kind)
            out[key] = sh.evaluate(plan, truth, mass, kind, masks[key], prob)
        for key in pred:
            out[key]["final"] = out[final_key(model, key, kind)]["permitted"]
        g.require(out["stream"] == out["bounded"], "row read mismatch")
        scores[kind] = out
    return scores


def selected(mode, report, audit, idx):
    buy = mode[idx, report]
    branch = report.clone()
    branch[buy] = 3 + audit[buy]
    return buy, branch


def apply(plan, gate, reply, secret, cases):
    buy, branch = selected(gate, reply, secret, cases.index)
    chosen = tuple(x[cases.index, branch] for x in plan)
    rows = cases._replace(index=torch.arange(len(reply)), target=None)
    path = trace(chosen, rows)
    return {"buy": buy, "probe": path[:, 1], "answer": path[:, 0]}


def rank2(delta):
    # One nonzero 2x2 minor is sufficient for three key rows by two value columns.
    i, j = torch.triu_indices(3, 3, offset=1)
    first, second = delta.unbind(-1)
    return (
        (first[..., i] * second[..., j] - first[..., j] * second[..., i]).abs() > 1e-12
    ).any(-1)


def snapshot(model, kind, freq, reply, secret, cases):
    x, e = a.support(freq)
    base = n.tensor(model["base"])
    standard = y.apply(a.design(x, e, "quadratic"), base).view(-1, 5, 4)
    key = final_key(model, "bounded", kind)
    masks = decisions(model, freq, {"quadratic": standard}, kind)
    buy, branch = selected(masks[key]["permitted"], reply, secret, cases.index)
    prior = freq[cases.index]
    signal = a.SIGNAL[branch]
    data = a.inputs(g.network(model["seed"]), prior, signal)
    state = r.read(data, n.tensor(model["weights"]["bounded"]), "bounded", True)
    # Also inspect the proposed edit if the unseen-environment gate refused the adapter.
    scores = y.apply(a.design(prior, signal, "quadratic"), base)
    if key == "bounded":
        scores = scores + state["correction"] / 4
    requests = cases._replace(index=torch.arange(len(reply)), target=None)
    path = trace(policy(scores, kind), requests)
    return {
        **state,
        "buy": buy,
        "answer": path[:, 0],
        "probe": path[:, 1],
        "scores": scores,
    }


def events(model):
    env, seed = model["env"], model["seed"]
    rng = torch.Generator().manual_seed(seed * 100 + 31)
    grid = y.GRID[3 * env + torch.randint(3, (256,), generator=rng)]
    history = y.log(grid, 8, rng)
    picks = f.pairs(history)
    freq = a.k.counts(history)
    x, z = a.m.verify(grid, 16, rng)
    secret = (x ^ z).flatten()
    reply = f.deliver(secret, rng)
    cases = targets(grid, seed)
    pred = p.estimates(model, freq, True)
    result = {}
    for kind in b.REQUESTS:
        gates = decisions(model, freq, pred, kind)
        rows = {}
        for key, q in pred.items():
            plan = d.policy(q, kind)
            rows[key] = {
                mode: apply(plan, gate, reply, secret, cases)
                for mode, gate in gates[key].items()
            }
        for key in pred:
            rows[key]["final"] = rows[final_key(model, key, kind)]["permitted"]
        for mode, v in rows["bounded"].items():
            g.require(
                all(x.equal(rows["stream"][mode][k]) for k, x in v.items()),
                "direct mismatch",
            )
        control = rows["bounded"]["final"]
        label = f.label(cases.target, kind)
        scores = {}
        for key, block in rows.items():
            scores[key] = {}
            for mode, u in block.items():
                base = final_key(model, key, kind) if mode == "final" else key
                detail = f.counts(u, rows[base]["never"], control, label, kind)
                scores[key][mode] = detail.sum(0).tolist()
        past = history
        snapshots = []
        for _ in range(4):
            snapshots.append(
                snapshot(model, kind, a.k.counts(past), reply, secret, cases)
            )
            past = f.exchange(past, picks)
        state = snapshots[0]
        g.require(
            all(v.equal(state[k]) for k, v in control.items()), "selected actions"
        )
        edits = f.compare(snapshots, picks[0][cases.index])
        rank = rank2(state["delta"])
        result[kind] = {
            "scores": scores,
            "edits": edits,
            "heads": rank.numel(),
            "rank2": int(rank.sum()),
        }
    return result


def report(model, items):
    return {
        "env": model["env"],
        "initial": model["initial"],
        "expected": expected(model, items),
        "events": events(model),
        "selection": model["selection"],
    }


@torch.inference_mode()
def study(path):
    with open(path) as fp:
        models = json.load(fp)
    items = n.histories()
    return {
        "expected_fields": sh.FIELDS,
        "event_fields": f.FIELDS,
        "rows": [report(v, items) for v in models],
    }


if __name__ == "__main__":
    a.setup()
    print(json.dumps(study(sys.argv[1]), sort_keys=True, allow_nan=False))
