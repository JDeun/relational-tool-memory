"""BOWERBIRD: pay for a probe using either command utility or source utility.

Only the simulator holds the potential outcomes. A policy sees two vectors
and five signed records and must request an action to see its one outcome.
"""

import json
from typing import NamedTuple

import rtm_repair_memodaydory_brolga as b
import rtm_repair_memodaydory_grassbird as g
import torch

COST = torch.tensor([0, 1, 2, 4], dtype=g.D) / 128


class Inputs(NamedTuple):
    x: torch.Tensor
    history: torch.Tensor


class Answers(NamedTuple):
    y: torch.Tensor
    source: torch.Tensor
    conflict: torch.Tensor
    correction: torch.Tensor
    switch: torch.Tensor


class Tool:
    def __init__(self, reply):
        self._reply = reply

    def __call__(self, action):
        if (
            action.dtype != torch.long
            or action.shape != (len(self._reply),)
            or not ((action >= 0) & (action < 4)).all()
        ):
            raise ValueError("one action per request")
        return self._reply.gather(1, action[:, None]).flatten().clone()


def world(seed, n, axis, noise, paired=False):
    rng = torch.Generator().manual_seed(seed)

    def draw(*shape):
        return torch.randint(8, shape, generator=rng)

    def sign(bits):
        return 2 * bits.long() - 1

    t = 2 * (draw(n) % 4) - 3
    change = draw(n) < 2
    bad = draw(n) < 4
    current = torch.where(change, -t, t)
    old = sign(draw(n, 3) < 4 + t[:, None])
    old[:, 0] *= sign(~bad)
    now = sign(draw(n, 2) < 4 + current[:, None])
    history = torch.cat([old, now], 1)
    source = sign(draw(n) < 4 + current)
    # Truthful audits and independent errors, separate from the future test.
    replies = torch.stack(
        [
            torch.zeros(n, dtype=torch.long),
            (bad ^ (draw(n) < 8 * noise)).long(),
            (change ^ (draw(n) < 8 * noise)).long(),
            (draw(n) < 4 + current).long(),
        ],
        1,
    )
    first, second = sign(draw(n) < 4), sign(draw(n) < 4)
    a = torch.stack([first, -first], 1) if paired else first[:, None]
    other = second[:, None].expand_as(a)
    bits = torch.stack([a, other], 2)
    central = 1.25 * bits[..., None] * axis
    x = central + torch.randn(n, 1, 2, 8, dtype=g.D, generator=rng)
    copies = a.shape[1]

    def expand(y):
        return y.repeat_interleave(copies, dim=0)

    gold = torch.where(source[:, None] > 0, other, a) > 0
    data = Inputs(x.flatten(0, 1), expand(history))
    ans = Answers(
        gold.flatten(),
        expand(source),
        (a != other).flatten(),
        expand(bad),
        expand(change),
    )
    return data, Tool(expand(replies)), ans


def cell(history):
    return ((history > 0).long() * (2 ** torch.arange(5))).sum(1)


def calibrate(seed, axis, noise, n=32768):
    data, ask, ans = world(seed, n, axis, noise)
    rng = torch.Generator().manual_seed(seed + 100)
    action = torch.randint(4, (n,), generator=rng)
    reply = ask(action)
    sign = (ans.source > 0).long()
    key = cell(data.history)
    ix = ((key * 4 + action) * 2 + reply) * 2 + sign
    counts = torch.bincount(ix, minlength=32 * 16).view(32, 4, 2, 2).double() + 1
    counts[:, 0, 0] = torch.bincount(2 * key + sign, minlength=64).view(32, 2) + 1
    counts[:, 0, 1] = 0
    totals = counts.sum(-1)
    prob = totals / totals.sum(-1, keepdim=True)
    moment = (counts[..., 1] - counts[..., 0]) / totals.clamp_min(1)
    return prob, moment, action.bincount(minlength=4).tolist()


def decide(prob, mean, a, z, policy):
    # Shape [request, action, reply]. Marginalize before observing a reply.
    if policy == "stop":
        return torch.zeros_like(a, dtype=torch.long)
    if policy == "source":
        margin = mean
    else:
        margin = ((1 - mean) * a[:, None, None] + (1 + mean) * z[:, None, None]) / 2
    return ((prob * (1 + margin.abs()) * 0.5).sum(-1) - COST).argmax(1)


def finish(net, data, d, first, previous, r, backend, *, write=True, route=None):
    x = data.x
    p = (1.25 * g.dot(first, d)).tanh()
    z = g.dot(x[:, 1], d)
    if route is None:
        route = (g.dot(first - x[:, 0], d) > 0).long() + 2 * (
            (p * r).abs() < 0.25
        ).long()
    score = ((1 - r) * p + (1 + r) * (1.25 * z).tanh()) / 2
    changed = x[:, 1] + (2 * score - z)[:, None] * d if write else x[:, 1]
    last = torch.empty_like(changed)
    for j, (groups, _) in enumerate(g.ROUTES):
        take = route == j
        if take.any():
            y, _ = g.step(
                net, changed[take], backend, j, g.restrict(previous, take, groups)
            )
            last[take] = y
    return g.Trace(first, route, changed, net.layer(last[:, None], 1)[:, 0]), score


class Selection(NamedTuple):
    action: torch.Tensor
    reply: torch.Tensor
    r: torch.Tensor
    score: torch.Tensor


def select(data, d, table, ask, first, policy):
    key = cell(data.history)
    prob, mean = (x[key] for x in table)
    a = (1.25 * g.dot(first, d)).tanh()
    z = (1.25 * g.dot(data.x[:, 1], d)).tanh()
    action = decide(prob, mean, a, z, policy)
    reply = ask(action)
    r = mean[torch.arange(len(key)), action, reply]
    return Selection(action, reply, r, ((1 - r) * a + (1 + r) * z) / 2)


def observe(net, data, d, table, ask):
    """Execute each counterfactual arm with its own decision and request."""
    features = {}
    scores = {}
    actions = {}
    routes = {}
    first, prior = g.step(net, data.x[:, 0], g.mat_step, 4)
    for name in (
        "write",
        "stop",
        "source",
        "reversed",
        "removed",
        "expanded",
        "output",
        "sum",
        "raw",
        "source_sum",
        "stop_sum",
    ):
        backend = g.expansion if name == "expanded" else g.mat_step
        if name == "expanded":
            one, h = g.step(net, data.x[:, 0], backend, 4)
        else:
            one, h = first, prior
        policy = name.removesuffix("_sum")
        choice = select(
            data, d, table, ask, data.x[:, 0] if name == "raw" else one, policy
        )
        actions[name] = choice.action
        if name in ("sum", "raw", "stop_sum", "source_sum"):
            scores[name] = choice.score
            continue
        r = -choice.r if name == "reversed" else choice.r
        trace, _ = finish(
            net, data, d, one, h, r, backend, write=name not in ("removed", "output")
        )
        features[name] = trace.last
        routes[name] = trace.route
        if name == "write":
            ref = trace
            event = choice
        elif name == "expanded":
            error = g.maximum(ref, trace)
            assert error < g.TOL
            assert all(
                torch.equal(a, z) for a, z in zip(choice[:3], event[:3], strict=True)
            )
        elif name == "output":
            features[name] = torch.cat(
                [trace.last, r[:, None], choice.score[:, None]], 1
            )
        elif name == "stop":
            stopped = trace
    # Delete and restore the purchased event in the ledger. No new call.
    ix = cell(data.history)
    moments = table[1]
    rs = moments[ix, 0, 0]
    rr = moments[ix, event.action, event.reply]
    withdrawn, _ = finish(net, data, d, first, prior, rs, g.mat_step)
    restored, _ = finish(net, data, d, first, prior, rr, g.mat_step)
    assert b.restored(withdrawn, stopped) and b.restored(restored, ref)
    return features, scores, actions, routes, error, withdrawn.last, restored.last


def grade(answers, scores, actions, routes):
    y = answers.y
    reference = scores["write"] > 0
    masks = {
        "all": torch.ones_like(y),
        "conflict": answers.conflict,
        "agree": ~answers.conflict,
        "true": answers.correction,
        "false": ~answers.correction,
        "switched": answers.switch,
        "stable": ~answers.switch,
    }
    report = {}
    for name, s in scores.items():
        pred = s > 0
        cost = COST[actions[name]]
        diff = ((reference == y).long() - (pred == y).long()).view(-1, 2).sum(1)
        checks = {}
        for lab, mask in masks.items():
            counts = b.contrast(pred, reference, y, mask)
            price = float(cost[mask].sum())
            checks[lab] = {**counts, "price": price, "net": counts["before"] - price}
        projection = 0
        if name in routes:
            projection = sum(
                t * g.cost(i)["projection_dots"]
                for i, t in enumerate(routes[name].bincount(minlength=4).tolist())
            )
        elif name != "raw":
            projection = 72 * len(y)
        report[name] = {
            "pairs": int((pred == y).view(-1, 2).all(1).sum()),
            "best_delta": int(diff.max()),
            "projection_dots": projection,
            "calls": actions[name].bincount(minlength=4).tolist(),
            "contrast": checks,
        }
    return report


def trial(seed, noise):
    cfg, w, _ = g.fixture(seed, rows=1, length=2)
    net = g.Dory(cfg, w, g.recurrent)
    rng = torch.Generator().manual_seed(seed + 10000)
    axis = torch.randn(8, generator=rng, dtype=g.D)
    axis = axis / axis.norm()
    seed += int(noise * 4) * 100000
    prob, mu, alloc = calibrate(seed + 20000, axis, noise)
    table = (prob, mu)
    data, ask, ans = world(seed + 30000, 2048, axis, noise)
    v = (data.x.sum(1) * (2 * ans.y.double() - 1)[:, None]).mean(0)
    d = v / v.norm()
    features = observe(net, data, d, table, ask)[0]
    weights = {k: b.fit(x, ans.y) for k, x in features.items() if k != "expanded"}
    test, ask, truth = world(seed + 40000, 1024, axis, noise, paired=True)
    states, scores, actions, routes, error, off, on = observe(net, test, d, table, ask)
    for k, x in states.items():
        scores[k] = b.design(x) @ weights["write" if k == "expanded" else k]
    scores["withdrawn"] = b.design(off) @ weights["write"]
    assert torch.equal(scores["withdrawn"], b.design(states["stop"]) @ weights["write"])
    actions["withdrawn"] = actions["stop"]
    routes["withdrawn"] = routes["stop"]
    error = max(error, (scores["expanded"] - scores["write"]).abs().max().item())
    assert error < g.TOL and torch.equal(scores["expanded"] > 0, scores["write"] > 0)
    assert torch.equal(b.design(on) @ weights["write"], scores["write"])
    assert torch.equal(b.design(off) @ weights["stop"], scores["stop"])
    return {
        "allocation": alloc,
        "max_error": error,
        "arms": grade(truth, scores, actions, routes),
    }


def study():
    report = {}
    for noise in (0, 0.25):
        trials = [trial(seed, noise) for seed in range(4401601, 4401609)]
        pool = b.combine(trials)
        arms = pool["arms"]
        gain = []
        for k, row in arms.items():
            margin = row["contrast"]["all"]["fixed"] - row["contrast"]["all"]["lost"]
            row["worst_leave_one_out"] = margin - row["best_delta"]
            if k != "write":
                gain.extend([margin, row["worst_leave_one_out"]])
        write, source = [arms[name]["contrast"]["all"] for name in ("write", "source")]
        pool["policy_pass"] = (
            write["price"] < source["price"] and write["net"] > source["net"]
        )
        pool["gate"] = min(gain) > 0
        pool["by_wiring"] = [
            {
                k: [m["contrast"]["all"]["before"], m["contrast"]["all"]["price"]]
                for k, m in x["arms"].items()
            }
            for x in trials
        ]
        report[str(noise)] = pool
    return {
        "summary": report,
        "checks": [
            "separate_requests",
            "match_routes",
            "match_scores",
            "withdraw_restore",
        ],
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(study(), sort_keys=True, separators=(",", ":")))
