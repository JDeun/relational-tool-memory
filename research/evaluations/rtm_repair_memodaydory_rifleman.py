"""RIFLEMAN: spend recurrent work only when held-out tools favor a second read."""

import json
from typing import NamedTuple

import rtm_repair_memodaydory_falconet as f
import torch
from rtm_repair_memodaydory_falconet import a, b, g

ARMS = ("write", "sum", "interaction", "removed", "reverse", "output")
SEEDS = range(5101101, 5101109)


class Run(NamedTuple):
    score: torch.Tensor
    mask: torch.Tensor
    cost: torch.Tensor
    route: torch.Tensor
    state: torch.Tensor
    last: torch.Tensor


def bucket(data, d, event):
    x = g.dot(data.x, d)
    same = ((x[:, 0] > 0) == (x[:, 1] > 0)).long()
    thresholds = x.new_tensor([0.1, 0.3, 0.6])
    level = torch.bucketize(event.score.abs(), thresholds)
    return level + 4 * same + 8 * (event.action > 0).long()


def screen(net, data, d, event, which, mask, backend):
    """Perform work on the selected subbatch only."""
    chosen = a.Inputs(data.x[mask], data.history[mask])
    r = event.r[mask]
    if which == "interaction":
        p, z = (1.25 * g.dot(chosen.x, d)).tanh().unbind(1)
        feature = torch.stack([p, z, r, r * p, r * z, p * z, p * z * r], 1)
        return feature, None
    first, prior = g.step(net, chosen.x[:, 0], backend, 4)
    if which == "sum":
        p = (1.25 * g.dot(first, d)).tanh()
        z = (1.25 * g.dot(chosen.x[:, 1], d)).tanh()
        return ((1 - r) * p + (1 + r) * z) / 2, None
    value = -r if which == "reverse" else r
    trace, mix = a.finish(
        net,
        chosen,
        d,
        first,
        prior,
        value,
        backend,
        write=which not in ("removed", "output"),
    )
    if which == "output":
        return torch.cat(
            [trace.last, r[:, None], mix[:, None], event.score[mask, None]], 1
        ), trace
    return trace.last, trace


def run(
    net,
    data,
    d,
    event,
    which,
    beta=None,
    table=None,
    backend=g.mat_step,
    indices=bucket,
):
    mask = (
        torch.ones_like(event.action, dtype=torch.bool)
        if table is None
        else table[indices(data, d, event)]
    )
    if which == "raw":
        mask = torch.zeros_like(mask)
    answer = event.score.clone()
    route = torch.full_like(event.action, -1)
    u = torch.zeros_like(data.x[:, 0])
    last = torch.zeros_like(u)
    if mask.any():
        features, trace = screen(net, data, d, event, which, mask, backend)
        answer[mask] = features if which == "sum" else b.design(features) @ beta
        if trace is not None:
            route[mask] = trace.route
            u[mask] = trace.written
            last[mask] = trace.last
    return Run(answer, mask, a.COST[event.action], route, u, last)


def choose(data, d, table, ask):
    return a.select(data, d, table, ask, data.x[:, 0], "raw")


def fit(net, data, d, table, ask, y):
    weights = {"sum": None}
    for name in ARMS:
        if name == "sum":
            continue
        event = choose(data, d, table, ask)
        features, _ = screen(net, data, d, event, name, torch.ones_like(y), g.mat_step)
        weights[name] = b.fit(features, y)
    return weights


def calibrate(index, y, old, new, size=16):
    gains = (new > 0).eq(y).long() - (old > 0).eq(y).long()
    return torch.zeros(size, dtype=torch.long).scatter_add_(0, index, gains) > 0


def gates(net, data, d, table, ask, y, weights, indices=bucket, size=16):
    policies = {}
    for k, coef in weights.items():
        event = choose(data, d, table, ask)
        result = run(net, data, d, event, k, coef)
        policies[k] = calibrate(
            indices(data, d, event), y, event.score, result.score, size
        )
    return policies


def projection(result, method):
    if method == "sum":
        return int(result.mask.sum()) * 72
    counts = result.route[result.route >= 0].bincount(minlength=4).tolist()
    return sum(n * g.cost(i)["projection_dots"] for i, n in enumerate(counts))


def equal_run(one, two):
    assert torch.equal(one.mask, two.mask) and torch.equal(one.route, two.route)
    assert torch.equal(one.score > 0, two.score > 0)
    err = max(
        (x - y).abs().max().item()
        for x, y in [
            (one.score, two.score),
            (one.state, two.state),
            (one.last, two.last),
        ]
    )
    assert err < g.TOL
    return err


def ledger(data, d, table, action, reply):
    r = table[1][a.cell(data.history), action, reply]
    p = (1.25 * g.dot(data.x[:, 0], d)).tanh()
    z = (1.25 * g.dot(data.x[:, 1], d)).tanh()
    return a.Selection(action, reply, r, ((1 - r) * p + (1 + r) * z) / 2)


def evaluate(net, data, d, table, ask, weights, policies, indices=bucket):
    answer = {}
    calls = {}
    methods = {}
    for name in ("raw", *ARMS, "expanded"):
        method = "write" if name == "expanded" else name
        for selective in [False] if name == "raw" else [False, True]:
            key = name + ("_gate" if selective else "")
            event = choose(data, d, table, ask)
            calls[key] = event
            methods[key] = method
            rule = policies[method] if selective else None
            backend = g.expansion if name == "expanded" else g.mat_step
            answer[key] = run(
                net, data, d, event, method, weights.get(method), rule, backend, indices
            )
    error = 0
    for suffix in ("", "_gate"):
        x, y = "write" + suffix, "expanded" + suffix
        assert b.restored(calls[x], calls[y])
        error = max(error, equal_run(answer[x], answer[y]))
    # Reverse the append. Check both endpoints with fresh chosen subbatches.
    ev = calls["write_gate"]
    off = torch.zeros_like(ev.action)

    def rebuild(act, reply):
        e = ledger(data, d, table, act, reply)
        return run(
            net,
            data,
            d,
            e,
            "write",
            weights["write"],
            policies["write"],
            g.mat_step,
            indices,
        )

    before = rebuild(off, off)
    restored = rebuild(ev.action, ev.reply)
    assert b.restored(before, rebuild(off, off))
    assert b.restored(restored, answer["write_gate"])
    answer["withdrawn"] = before
    methods["withdrawn"] = "write"
    calls["withdrawn"] = ledger(data, d, table, off, off)
    return answer, calls, methods, error


def grade(raw, truth):
    answer, calls, methods, error = raw
    target = truth.y
    candidate = answer["write_gate"].score > 0
    original = answer["raw"].score > 0
    event = calls["raw"]
    is_true = truth.correction
    masks = {
        "all": torch.ones_like(target),
        "conflict": truth.conflict,
        "agree": ~truth.conflict,
        "true": is_true,
        "false": ~is_true,
        "switched": truth.switch,
        "stable": ~truth.switch,
        **{f"action_{i}": event.action == i for i in range(4)},
    }
    report = {}
    for name, v in answer.items():
        guess = v.score > 0
        local = (
            ((candidate == target).long() - (guess == target).long()).view(-1, 2).sum(1)
        )
        gross = float(v.cost.sum())
        report[name] = {
            "selected": int(v.mask.sum()),
            "dots": projection(v, methods[name]),
            "pairs": int((guess == target).view(-1, 2).all(1).sum()),
            "price": gross,
            "net": int((guess == target).sum()) - gross,
            "best_delta": int(local.max()),
            "contrast": {
                k: b.contrast(guess, candidate, target, m) for k, m in masks.items()
            },
            "versus_raw": b.contrast(original, guess, target, masks["all"]),
        }
    full = answer["write"].score > 0
    # This trace is diagnostic only. Never return a target-dependent decision.
    oracle = int(((original == target) | (full == target)).sum())
    return {
        "arms": report,
        "max_error": error,
        "oracle": oracle,
        "calls": event.action.bincount(minlength=4).tolist(),
    }


def setup(seed, noise):
    cfg, w, _ = g.fixture(seed, rows=1, length=2)
    net = g.Dory(cfg, w, g.recurrent)
    rng = torch.Generator().manual_seed(seed + 10000)
    axis = torch.randn(8, dtype=g.D, generator=rng)
    axis = axis / axis.norm()
    root = seed + int(noise * 4) * 100000
    observations = f.observations(root + 20000, axis, noise)
    table, _ = f.tables(observations, "symmetric")
    data, ask, ans = a.world(root + 30000, 2048, axis, noise)
    direction = (data.x.sum(1) * (2 * ans.y.double() - 1)[:, None]).mean(0)
    d = direction / direction.norm()
    weights = fit(net, data, d, table, ask, ans.y)
    gate = a.world(root + 40000, 4096, axis, noise)
    test = a.world(root + 50000, 1024, axis, noise, paired=True)
    return net, d, table, weights, gate, test


def trial(seed, noise):
    net, d, table, weights, gate, test = setup(seed, noise)
    data, ask, y = gate
    policies = gates(net, data, d, table, ask, y.y, weights)
    data, ask, truth = test
    result = grade(evaluate(net, data, d, table, ask, weights, policies), truth)
    result["write_cells"] = policies["write"].long().tolist()
    return result


def summarize(rows):
    summary = b.combine(rows)
    arms = summary["arms"]
    margins = []
    for name, v in arms.items():
        stats = v["contrast"]["all"]
        gap = stats["fixed"] - stats["lost"]
        v["worst_leave_one_out"] = gap - v["best_delta"]
        if name != "write_gate":
            margins.extend([gap, v["worst_leave_one_out"]])
    summary["gate"] = min(margins) > 0
    summary["selection_pass"] = all(
        arms[name]["net"] < arms["write_gate"]["net"]
        and arms[name]["contrast"]["all"]["before"]
        < arms["write_gate"]["contrast"]["all"]["before"]
        for name in ("raw", "write")
    )
    summary["by_wiring"] = [
        {
            k: [v["contrast"]["all"]["before"], v["selected"]]
            for k, v in item["arms"].items()
        }
        for item in rows
    ]
    return summary


def study():
    return {
        "seeds": list(SEEDS),
        "summary": {str(p): summarize([trial(s, p) for s in SEEDS]) for p in (0, 0.25)},
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(study(), sort_keys=True, separators=(",", ":")))
