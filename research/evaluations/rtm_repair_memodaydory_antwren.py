"""ANTWREN. Two controlled measurements chosen by a contextual relation layer."""

import json

import rtm_repair_memodaydory_albatross as a
import torch
from rtm_repair_memodaydory_albatross import D, c, l
from rtm_repair_memodaydory_bobwhite import LATENT

SEEDS = range(35901001, 35901009)
RATES = torch.tensor([7, 6, 6, 3], dtype=D) / 8
GRID = torch.tensor(LATENT, dtype=D)
SIG = torch.tensor([-1.0, 1.0], dtype=D)
ALL = torch.arange(4)
EYE = torch.eye(4, dtype=D)


def errors(n, rng):
    return torch.where(c.uniform((n, 4), rng) < (1 + RATES) / 2, 1.0, -1.0).double()


def episode(g, u, rng):
    n = len(g)
    row = torch.arange(n)
    f = c.sign((n, 4), rng)
    obs = f[:, :, None] * u + torch.randn((n, 4, 8), generator=rng, dtype=D)
    index = c.uniform((n, 4, 4), rng).argsort(2)[:, :, :2]
    signs = c.sign((n, 4, 2), rng)
    k = torch.randint(4, (n,), generator=rng)
    tags = (3 * signs[:, :, :, None] * a.EYE[index]).reshape(n, 4, 8)
    query = torch.cat((torch.zeros(n, 4, dtype=D), 3 * a.EYE[k]), 1)
    x = torch.cat((obs, tags, query[:, None]), 1)
    truth = f[row[:, None], index[row, k]] * signs[row, k]
    t = truth[row, (g < 0).long()]
    latent = torch.cat((g[:, None], truth, t[:, None]), 1)
    tape = latent * errors(n, rng)

    def execute(actions):
        return tape[row, actions]

    return x, t, execute


def initial(lam, belief):
    mean = torch.cat((lam[:, None], belief, torch.zeros_like(lam[:, None])), 1)
    return (1 + mean[:, :, None] * SIG) / 2


def contract(w, explicit=False):
    if explicit:
        state = w[..., ALL, (GRID > 0).long()].prod(-1)
        z = state.sum(-1)
        s = (state * GRID[:, 3]).sum(-1)
        cross = state @ (GRID * GRID[:, 3:])
        return z, s, cross
    g, x, y, v = w.unbind(-2)
    gm, gp = g.unbind(-1)

    def sums(z):
        return z.sum(-1), z[..., 1] - z[..., 0]

    xs, xd = sums(x)
    ys, yd = sums(y)
    ax, bx = sums(x * v)
    ay, by = sums(y * v)
    pos = gp * ax * ys
    neg = gm * ay * xs
    left = gp * bx * ys
    right = gm * by * xs
    z = pos + neg
    return (
        z,
        left + right,
        torch.stack((left - right, pos + gm * by * xd, neg + gp * bx * yd, z), -1),
    )


def score(w, rates, explicit):
    z, s, cross = contract(w, explicit)
    return torch.maximum(s.abs()[..., None], (cross * rates).abs()), z


def choose(z):
    return (z >= z.amax(-1, keepdim=True) - 1e-12).long().argmax(-1)


def plan(w, rates, kind, explicit):
    if kind == "greedy":
        value, mass = score(w, rates, explicit)
        return choose(value / mass[:, None]), None
    # Both hypothetical signs, with the likelihood of each already included.
    multiplier = (
        1
        + torch.diag(rates)[:, None, :, None]
        * SIG[None, :, None, None]
        * SIG[None, None, None, :]
    )
    candidates = w[:, None, None] * multiplier[None]
    values, _ = score(candidates, rates, explicit)
    values.masked_fill_(EYE[None, :, None, :].bool(), -torch.inf)
    total = contract(w, explicit)[0]
    if kind == "fixed":
        pair = values.mean(2) / total[:, None, None]
        choice = choose(pair.flatten(1))
        return choice // 4, choice % 4
    return choose(values.amax(3).mean(2) / total[:, None]), None


def update(w, rates, action, sign):
    return w * (
        1 + (sign * rates[action])[:, None, None] * EYE[action][:, :, None] * SIG
    )


def run(w, rates, execute, kind="planned", explicit=False):
    j, k = plan(w, rates, kind, explicit)
    first = execute(j)
    post = update(w, rates, j, first)
    if k is None:
        val, z = score(post, rates, explicit)
        val.masked_fill_(EYE[j].bool(), -torch.inf)
        k = choose(val / z[:, None])
    assert torch.all(j != k)
    second = execute(k)
    end = update(post, rates, k, second)
    mass, avg, _ = contract(end, explicit)
    assert torch.all(mass > 0)
    return (j, first, k, second), post, end, avg / mass


def replay(w, rates, record):
    j, first, k, second = record
    h = update(w, rates, j, first)
    end = update(h, rates, k, second)
    mass, avg, _ = contract(end)
    return h, end, avg / mass


def trial(net, u, axes, mode, rng, rates):
    rules, _ = c.calibration(mode, rng)
    g, _, r, _ = c.generate(mode, 512, rng)
    bad = r.clone()
    bad[:, 0] *= -1
    lam = rules["policy"][c.index(r)].repeat_interleave(2)
    dirty = rules["policy"][c.index(bad)].repeat_interleave(2)
    x, y, execute = episode(g.repeat_interleave(2), u, rng)
    h = net.layer(net.layer(x, 0), 1)
    evidence = a.decode(h, axes[2])[-1]
    w = initial(lam, evidence)
    spoiled = initial(dirty, evidence)
    obs, _intermediate, _end, estimate = run(w, rates, execute)
    ref = run(w, rates, execute, explicit=True)
    assert all(torch.equal(i, j) for i, j in zip(obs, ref[0], strict=True))
    assert torch.equal(estimate > 0, ref[-1] > 0)
    old, *states = run(spoiled, rates, execute)
    restored = replay(w, rates, old)
    for reports, reference in ((r, restored), (bad, states), (r, restored)):
        start = initial(
            rules["policy"][c.index(reports)].repeat_interleave(2), evidence
        )
        assert all(
            torch.equal(i, j)
            for i, j in zip(replay(start, rates, old), reference, strict=True)
        )
    arms = {
        "planned": estimate,
        "direct": ref[-1],
        "off": run(initial(lam * 0, evidence), rates, execute)[-1],
        "inverted": run(initial(-lam, evidence), rates, execute)[-1],
        "wrong": states[-1],
        "repaired": restored[-1],
        "none": a.mix(evidence, lam),
        "greedy": run(w, rates, execute, "greedy")[-1],
        "fixed": run(w, rates, execute, "fixed")[-1],
        "raw": run(initial(lam, a.decode(x, axes[0])[-1]), rates, execute)[-1],
    }
    sequence = (old[0] != obs[0]) | (old[2] != obs[2])
    changed = obs[0] != old[0]
    pred = estimate > 0
    mismatch = pred != (restored[-1] > 0)
    assert not (mismatch & ~sequence).any()
    return {
        "first": int(changed.sum()),
        "sequence": int(sequence.sum()),
        "mismatch": int(mismatch.sum()),
        "error": float((estimate - ref[-1]).abs().max()),
        "actions": torch.bincount(obs[0], minlength=4).tolist(),
        "arms": {
            k: l.counts(pred.view(-1, 2), (val > 0).view(-1, 2), (y > 0).view(-1, 2))
            for k, val in arms.items()
        },
    }


@torch.inference_mode()
def wiring(seed):
    rng = torch.Generator().manual_seed(seed + 100)
    cfg, w, _ = a.fixture(seed, rows=1, length=9)
    net = a.Dory(cfg, w, a.recurrent)
    u = a.vector(rng)
    axes = a.train(net, u, rng)
    x, y = a.context(torch.ones(512, dtype=D), u, rng)
    base = a.original(net, x, axes)
    assert torch.equal(base, a.replace(net, x, axes))
    control = c.sign((512, 4), rng)
    response = control * errors(512, rng)
    rates = (control * response).mean(0)
    test = {k: trial(net, u, axes, k, rng, rates) for k in a.MODES}
    return {
        "seed": seed,
        "general": int(((base > 0) == (y > 0)).sum()),
        "rates": rates.tolist(),
        "test": test,
    }


def study(seeds=SEEDS):
    wires = [wiring(s) for s in seeds]
    test = {}
    for k in a.MODES:
        rows = [w["test"][k] for w in wires]
        totals = {a: sum(t[a] for t in rows) for a in ("first", "sequence", "mismatch")}
        test[k] = {
            **totals,
            "error": max(t["error"] for t in rows),
            "actions": [sum(t["actions"][j] for t in rows) for j in range(4)],
            "arms": l.reduce([t["arms"] for t in rows]),
        }
    wins = {
        j: all(l.wins(test[k]["arms"], j) for k in ("base", "early"))
        for j in test["base"]["arms"]
    }
    benefit = all(wins[k] for k in ("greedy", "fixed", "off"))
    return {
        "test": test,
        "wires": wires,
        "wins": wins,
        "general": sum(r["general"] for r in wires),
        "benefit": benefit,
        "restored": True,
        "preserved": True,
        "candidate": benefit and wins["direct"] and wins["raw"],
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
