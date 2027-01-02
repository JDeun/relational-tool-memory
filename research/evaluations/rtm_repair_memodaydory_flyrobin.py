"""FLYROBIN. Learn from separately forced and ordinary events, then write in Dory."""

import json

import rtm_repair_memodaydory_woodswallow as s
import torch
from rtm_repair_memodaydory_woodswallow import g, t, w

SEEDS = range(5102701, 5102721)
ARMS = ("write", "expanded", "removed", "reverse", "output", "residual")


def encode(data, frame, mass, vote, event):
    rows = torch.arange(len(data.x))
    cond = vote[rows, event.action, event.reply] / mass[rows, event.action, event.reply]
    assert (cond.abs() < 1).all()
    coords = cond.atanh() / 1.25
    x = data.x + (coords - g.dot(data.x, frame.shared))[..., None] * frame.shared
    recovered = ((1.25 * g.dot(x, frame.shared)).tanh() * event.probability).sum(1)
    err = (recovered - event.score).abs().max().item()
    assert err < g.TOL
    return x, err


def forward(net, frame, table, data, ask, prior, name):
    mass, vote = s.possibilities(frame, table, data, prior)
    action = w.act(mass, vote)
    event = w.read(mass, vote, action, ask(action))
    signal = event.source
    d = frame.shared
    write = name not in ("removed", "output")
    err = 0.0
    if write:
        x, err = encode(data, frame, mass, vote, event)
    else:
        x = data.x
    r = -signal if name == "reverse" else signal
    if not write:
        r = r * 0
    fn = g.expansion if name == "expanded" else g.mat_step
    trace = g.run(net, x, d, r, torch.zeros_like(r, dtype=torch.bool), fn, write=write)
    features = trace.last
    if name == "output":
        raw = (1.25 * g.dot(data.x, d)).tanh()
        z = (raw * event.probability).sum(1)
        features = torch.cat([features, signal[:, None], z[:, None]], 1)
    return event, x, trace, features, err


def train(seed, axes, frame, table):
    model = g.Dory(*g.fixture(seed, rows=1, length=2)[:2], g.recurrent)
    data, ask, truth = t.world(seed + 900000, 2048, axes)
    prior = s.PRIOR.new_tensor([1, 0, 0, 0])
    weights = {}
    for name in ARMS:
        if name == "expanded":
            continue
        event, _, _, features, _ = forward(model, frame, table, data, ask, prior, name)
        target = truth.y.double() * 2 - 1
        if name == "residual":
            target = target - event.score
        h = t.b.design(features)
        weights[name] = torch.linalg.solve(
            h.T @ h + torch.eye(h.size(1), dtype=h.dtype), h.T @ target
        )
    return model, weights


def predict(model, weights, frame, table, data, ask, prior, name):
    event, x, trace, h, err = forward(model, frame, table, data, ask, prior, name)
    score = t.b.design(h) @ weights["write" if name == "expanded" else name]
    if name == "residual":
        score += event.score
    return event, x, trace, score, err


def scenario(model, weights, frame, table, seed, j, axes):
    ordinary, forced, data, ask, truth = s.worlds(seed, j, axes)
    first, second = s.evidence(ordinary, forced, frame, table)
    sets, preds = s.policy(frame, table, data, ask, first, second, j)

    def run(prior, name):
        return predict(model, weights, frame, table, data, ask, prior, name)

    arms = {name: run(sets["half"], name) for name in ARMS}
    # Withdrawing an intervention returns to the actual 128-record prefix.
    arms["prefix"] = run(sets["prefix"], "write")
    arms["passive"] = run(sets["passive"], "write")
    arms["forced"] = run(sets["forced"], "write")
    for name, logs in [
        ("prefix", first[:128]),
        ("write", torch.cat([first[:128], second[128:]])),
    ]:
        old = arms[name]
        again = run(s.posterior(logs), "write")
        assert t.b.restored(old[0], again[0]) and torch.equal(old[1], again[1])
        assert t.b.restored(old[2], again[2]) and torch.equal(old[3], again[3])
    a1, a2 = arms["write"], arms["expanded"]
    assert torch.equal(a1[1], a2[1]) and torch.equal(a1[3] > 0, a2[3] > 0)
    err = max(
        g.maximum(a1[2], a2[2]),
        (a1[3] - a2[3]).abs().max().item(),
        *(row[4] for row in arms.values()),
    )
    assert err < g.TOL
    assert all(t.b.restored(arms[k][0], preds["half"]) for k in ARMS)
    return s.grade(j, sets, preds, truth), grade(arms, preds["half"], truth, err)


def grade(arms, direct, truth, err):
    responses = {k: v[3] > 0 for k, v in arms.items()}
    responses["direct"] = direct.score > 0
    y = truth.y
    masks = {
        "all": torch.ones_like(y),
        "conflict": truth.conflict,
        "agree": ~truth.conflict,
        "true": truth.correction,
        "false": ~truth.correction,
        "switch": truth.switch,
        "stable": ~truth.switch,
    }
    out = {}
    for name, answer in responses.items():
        ok = answer == y
        dots = 0
        event = direct
        if name != "direct":
            event = arms[name][0]
            routes = arms[name][2].route.bincount(minlength=4).tolist()
            dots = sum(n * g.cost(i)["projection_dots"] for i, n in enumerate(routes))
        price = float(w.a.COST[event.action].sum())
        row = {
            "correct": int(ok.sum()),
            "pairs": int(ok.view(-1, 2).all(1).sum()),
            "dots": dots,
            "price": price,
            "net": int(ok.sum()) - price,
        }
        for ref in ("prefix", "passive", "forced", "direct", "expanded"):
            changes = (ok.long() - (responses[ref] == y).long()).view(-1, 2).sum(1)
            row[ref] = {
                "delta": int(changes.sum()),
                "best_delta": int(changes.max()),
                "groups": {
                    k: t.b.contrast(responses[ref], answer, y, m)
                    for k, m in masks.items()
                },
            }
        out[name] = row
    return {"max_error": err, "arms": out}


def average(sets, n):
    out = {}
    for name in sets["stable"]:
        row = sets["stable"][name]
        out[name] = {
            item: sum(
                float(wt) * sets[law][name][item]
                for wt, law in zip(s.PRIOR, s.NAMES, strict=True)
            )
            for item in ("correct", "pairs", "price", "net", "identified")
            if item in row
        }
        out[name]["accuracy"] = out[name]["correct"] / (1024 * n)
        if "identified" in row:
            out[name]["id_rate"] = out[name]["identified"] / n
    return out


def study():
    trials = []
    for seed in SEEDS:
        axes, frame, table, _ = w.train(seed)
        model, weights = train(seed, axes, frame, table)
        items = [
            scenario(model, weights, frame, table, seed, j, axes) for j in range(4)
        ]
        trials.append(
            {
                name: {"belief": v[0], "model": v[1]}
                for name, v in zip(s.NAMES, items, strict=True)
            }
        )
    result = t.b.combine(trials)
    for label, v in result.items():
        for key, row in v["model"]["arms"].items():
            for other in ("prefix", "passive", "forced", "direct", "expanded"):
                z = row[other]
                z["min_leave_one_out"] = z["delta"] - z["best_delta"]
            row["hits_by_wiring"] = [
                u[label]["model"]["arms"][key]["correct"] for u in trials
            ]
        assert v["model"]["arms"]["write"]["expanded"]["delta"] == 0
    strategies = average({k: v["belief"] for k, v in result.items()}, len(SEEDS))
    models = average({k: v["model"]["arms"] for k, v in result.items()}, len(SEEDS))
    passed = all(
        strategies["half"][metric] > strategies[alt][metric]
        for metric in ("net", "identified")
        for alt in ("forced", "passive")
    )
    return {
        "summary": result,
        "seeds": list(SEEDS),
        "strategies": strategies,
        "models": models,
        "restored": True,
        "gate": models["write"]["accuracy"] > models["expanded"]["accuracy"],
        "replicated": passed,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(study(), sort_keys=True, separators=(",", ":")))
