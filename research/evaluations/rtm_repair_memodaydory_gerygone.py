"""GERYGONE. A latent tool source also changes the meaning of a command."""

import json
import math
from typing import NamedTuple

import rtm_repair_memodaydory_rifleman as r
import torch
from rtm_repair_memodaydory_rifleman import a, b, f, g

D = g.D
SEEDS = range(5101401, 5101409)
METHODS = ("two", "four", "sum", "write", "zero", "reverse", "output")


class Basis(NamedTuple):
    axes: torch.Tensor
    shared: torch.Tensor


def world(seed, n, axes, paired=False, noise=0.125):
    """Generate a new tool and a finite response surface per independent case."""
    rng = torch.Generator().manual_seed(seed)

    def draw(*shape):
        return torch.randint(8, shape, generator=rng)

    def sign(s):
        return 2 * s.long() - 1

    t = 2 * (draw(n) % 4) - 3
    turn = draw(n) < 2
    error = draw(n) < 4
    current = torch.where(turn, -t, t)
    old = sign(draw(n, 3) < 4 + t[:, None])
    old[:, 0] *= sign(~error)
    now = sign(draw(n, 2) < 4 + current[:, None])
    h = torch.cat([old, now], 1)
    src = sign(draw(n) < 4 + current)
    potential = torch.stack(
        [
            torch.zeros(n, dtype=torch.long),
            (error ^ (draw(n) < 8 * noise)).long(),
            (turn ^ (draw(n) < 8 * noise)).long(),
            (draw(n) < 4 + current).long(),
        ],
        1,
    )
    first, second = sign(draw(n) < 4), sign(draw(n) < 4)
    first = torch.stack((first, -first), 1) if paired else first[:, None]
    second = second[:, None].expand_as(first)
    latent = torch.stack([first, second], 2)
    template = axes[(src > 0).long()]
    x = 1.25 * latent[..., None] * template[:, None, None, :] + torch.randn(
        n, 1, 2, 8, generator=rng, dtype=D
    )

    def repeat(v):
        return v.repeat_interleave(first.size(1), 0)

    truth = torch.where(src[:, None] > 0, second, first) > 0
    answers = a.Answers(
        truth.flatten(),
        repeat(src),
        (first != second).flatten(),
        repeat(error),
        repeat(turn),
    )
    return a.Inputs(x.flatten(0, 1), repeat(h)), a.Tool(repeat(potential)), answers


def normalize(v):
    return v / v.norm(dim=-1, keepdim=True)


def basis(data, truth):
    i = torch.arange(len(data.x))
    src = (truth.source > 0).long()
    oriented = data.x[i, src] * (truth.y.double() * 2 - 1)[:, None]
    axes = normalize(torch.stack([oriented[src == j].mean(0) for j in (0, 1)]))
    return Basis(axes, normalize(axes.sum(0)))


def geometry(seed, angle):
    rng = torch.Generator().manual_seed(seed + 10000)
    u, v = torch.randn((2, 8), generator=rng, dtype=D)
    d = normalize(u)
    e = normalize(v - (v @ d) * d)
    center = math.cos(math.radians(angle)) * d
    offset = math.sin(math.radians(angle)) * e
    return torch.stack([center - offset, center + offset])


def update(dots, prior):
    # Marginalize over the two independent command signs conditional on source.
    log_lik = torch.logaddexp(1.25 * dots, -1.25 * dots).sum(1)
    logits = torch.stack([1 - prior, 1 + prior], 1).log() + log_lik
    return 2 * torch.softmax(logits, 1)[:, 1] - 1


def directional(p, z, rho):
    return ((1 - rho) * (1.25 * p).tanh() + (1 + rho) * (1.25 * z).tanh()) / 2


def aligned(x, frame, prior):
    dots = x @ frame.axes.T
    rho = update(dots, prior)
    pair = dots.diagonal(dim1=1, dim2=2)
    residual = x + (pair - g.dot(x, frame.shared))[:, :, None] * frame.shared
    return residual, rho, pair


def core(net, x, frame, prior, name, backend):
    if name == "two":
        p = g.dot(x[:, 0], frame.axes[0])
        z = g.dot(x[:, 1], frame.axes[1])
        return directional(p, z, prior), None, prior
    values, rho, pair = aligned(x, frame, prior)
    if name == "four":
        return directional(pair[:, 0], pair[:, 1], rho), None, rho
    if name == "sum":
        first, _ = g.step(net, values[:, 0], backend, 4)
        return directional(g.dot(first, frame.shared), pair[:, 1], rho), None, rho
    if name == "reverse":
        rho = -rho
    if name == "zero":
        rho = rho * 0
    ctx = torch.zeros_like(rho, dtype=torch.bool)
    trace = g.run(net, values, frame.shared, rho, ctx, backend, write=name != "output")
    if name == "output":
        combined = directional(pair[:, 0], pair[:, 1], rho)
        return torch.cat([trace.last, combined[:, None], rho[:, None]], 1), trace, rho
    return trace.last, trace, rho


def execute(net, data, frame, event, name, weight=None, gate=None, backend=g.mat_step):
    mask = (
        torch.ones_like(event.action, dtype=torch.bool)
        if gate is None
        else gate[r.bucket(data, frame.shared, event)]
    )
    if name == "raw":
        mask = torch.zeros_like(mask)
    score = event.score.clone()
    route = torch.full_like(event.action, -1)
    state, last = torch.zeros_like(data.x[:, 0]), torch.zeros_like(data.x[:, 1])
    rho = event.r.clone()
    if mask.any():
        out, trace, rho[mask] = core(
            net, data.x[mask], frame, event.r[mask], name, backend
        )
        score[mask] = out if weight is None else b.design(out) @ weight
        if trace is not None:
            route[mask] = trace.route
            state[mask] = trace.written
            last[mask] = trace.last
    return r.Run(score, mask, a.COST[event.action], route, state, last), rho


def train(net, data, ask, truth, table, frame, gate):
    weights = {}
    for name in METHODS:
        ev = r.choose(data, frame.shared, table, ask)
        out, _, _ = core(net, data.x, frame, ev.r, name, g.mat_step)
        weights[name] = b.fit(out, truth.y) if out.ndim == 2 else None
    sample, query, ans = gate
    policies = {}
    for name in METHODS:
        ev = r.choose(sample, frame.shared, table, query)
        z, _ = execute(net, sample, frame, ev, name, weights[name])
        policies[name] = r.calibrate(
            r.bucket(sample, frame.shared, ev), ans.y, ev.score, z.score
        )
    return weights, policies


def evaluate(net, data, ask, table, frame, weights, policies):
    predictions = {}
    actions = {}
    methods = {}
    aux = {}
    for arm in ("raw", *METHODS, "expanded"):
        name = "write" if arm == "expanded" else arm
        for selective in [False] if arm == "raw" else [False, True]:
            tag = arm + ("_gate" if selective else "")
            methods[tag] = name
            ev = r.choose(data, frame.shared, table, ask)
            actions[tag] = ev
            run, belief = execute(
                net,
                data,
                frame,
                ev,
                name,
                weights.get(name),
                policies[name] if selective else None,
                g.expansion if arm == "expanded" else g.mat_step,
            )
            predictions[tag] = run
            aux[tag] = belief
    error = 0.0
    for suffix in ("", "_gate"):
        i, j = "write" + suffix, "expanded" + suffix
        assert b.restored(actions[i], actions[j])
        assert torch.equal(aux[i], aux[j])
        error = max(error, r.equal_run(predictions[i], predictions[j]))
    source = actions["write_gate"]

    def ledger(ac, reply):
        ev = r.ledger(data, frame.shared, table, ac, reply)
        z, p = execute(
            net, data, frame, ev, "write", weights["write"], policies["write"]
        )
        return ev, z, p

    no = torch.zeros_like(source.action)
    off = ledger(no, no)
    replay = ledger(source.action, source.reply)
    assert b.restored(replay[0], source) and b.restored(
        replay[1], predictions["write_gate"]
    )
    assert torch.equal(replay[2], aux["write_gate"])
    before = ledger(no, no)
    assert (
        b.restored(off[0], before[0])
        and b.restored(off[1], before[1])
        and torch.equal(off[2], before[2])
    )
    actions["withdrawn"], predictions["withdrawn"], _ = off
    methods["withdrawn"] = "write"
    return (predictions, actions, methods, error), aux["four"], source.r


def trial(seed, angle):
    net = g.Dory(*g.fixture(seed, rows=1, length=2)[:2], g.recurrent)
    root = seed + 300000 + 100000 * (angle // 30)
    axes = geometry(seed, angle)
    # Calibration uses only five records, action, reply and source.
    table, _ = f.tables(f.observations(root + 20000, axes[0], 0.125), "symmetric")
    data, ask, truth = world(root + 30000, 2048, axes)
    frame = basis(data, truth)
    gate = world(root + 40000, 4096, axes)
    weights, policies = train(net, data, ask, truth, table, frame, gate)
    test, query, labels = world(root + 50000, 1024, axes, True)
    scores, post, prior = evaluate(net, test, query, table, frame, weights, policies)
    result = r.grade(scores, labels)
    result["write_cells"] = policies["write"].long().tolist()
    result["source_hits"] = [
        int(((p > 0) == (labels.source > 0)).sum()) for p in (prior, post)
    ]
    return result


def study(seeds=SEEDS):
    summary = {}
    for angle in (0, 30, 60):
        s = r.summarize([trial(seed, angle) for seed in seeds])
        answer = s["arms"]["write_gate"]["contrast"]["all"]["before"]
        for name in ("raw", "two", "four"):
            s["beats_" + name] = answer > s["arms"][name]["contrast"]["all"]["before"]
        summary[str(angle)] = s
    return {"seeds": list(seeds), "summary": summary}


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(study(), sort_keys=True, separators=(",", ":")))
