"""LOUVAR. Fit a latent joint prior and ask a reference before sensor inference."""

import json
from typing import NamedTuple

import numpy as np
import rtm_repair_memodaydory_leatherjacket as j
import rtm_repair_memodaydory_sawtooth as m
import torch
from torch.nn import functional as F

b, d, f, o, D = m.b, m.d, m.f, m.o, m.D
PHASES = ("train", "valid", "test")
METHODS = ("joint", "independent", "stop", "tool")
TABLE = torch.tensor(j.CHANNEL, dtype=D)


def schedule(base=2806001):
    envs = []
    keys = ["prior", "past", "past_noise"] + [
        k + v for k in PHASES for v in ("_ids", "_read", "_follow")
    ]
    for t in range(8):
        start = base + 100 * t
        env = b.schedule(start, 1)[0]
        env.update(
            dict(zip(keys, range(start + 41, start + 41 + len(keys)), strict=True))
        )
        envs.append(env)
    flat = [
        k
        for env in envs
        for v in env.values()
        for k in (v.values() if isinstance(v, dict) else (v,))
    ]
    if len(flat) != len(set(flat)):
        raise ValueError("seed overlap")
    return envs


def learn(env):
    p = j.normalize(
        np.random.default_rng(env["prior"]).permutation([1, 2, 3, 5, 8, 13, 21, 34])
    )
    idx = j.draw(p, 384, env["past"])
    history = j.CHANNEL[idx][:, j.ARCHIVE] * j.noise(env["past_noise"], (384, 4))
    joint = j.fit(j.ARCHIVE, history)
    return p, {
        "joint": joint,
        "independent": j.fit(j.ARCHIVE, history, True),
        "stop": joint,
        "tool": joint,
    }


def add(state, command, reply):
    row = command.clamp_min(0) // 2
    key = F.one_hot(row, 3).to(D)
    change = F.one_hot(command % 2, 2) * reply[:, None]
    if reply[command < 0].count_nonzero():
        raise ValueError("nonzero skipped event")
    v = state[torch.arange(len(state)), 0, row] + change
    return o.g.s.advance(
        state,
        state.new_zeros(len(row), 1),
        state.new_ones(len(row), 1),
        key[:, None, None],
        v[:, None, None],
    )


def start(x):
    state = torch.zeros(len(x), 1, 3, 2, dtype=D)
    for step, c in enumerate(j.CONTEXT):
        state = add(
            state, torch.full((len(x),), c), torch.as_tensor(x[:, step], dtype=D)
        )
    return state


def belief(prior, state):
    z = state.view(-1, 6)
    # Powers common to all hypotheses cancel even after a correction.
    n = (z @ TABLE.T + z.abs().sum(1, keepdim=True)) / 2
    return j.normalize(7.0 ** n.numpy() * np.tile(prior, 2))


def command(w, actions):
    values = [(21 / 128) * abs(w @ j.CURRENT)]
    for c in actions:
        gain = sum(
            abs((w * ((4 + 3 * y * j.CHANNEL[:, c]) / 8)) @ j.CURRENT) for y in (-1, 1)
        )
        values.append((21 / 128) * gain - 1 / 64)
    return np.array([-1, *actions])[j.top(np.stack(values, axis=1))]


class Decision(NamedTuple):
    action: torch.Tensor
    reply: torch.Tensor
    state: torch.Tensor
    mean: torch.Tensor
    direct: torch.Tensor


def inspect(prior, x, device, actions):
    prefix = start(x)
    chosen = command(belief(prior, prefix), actions)
    full = j.normalize(j.likelihood(x, j.CONTEXT) * np.tile(prior, 2))
    if not np.array_equal(chosen, command(full, actions)):
        raise ArithmeticError("direct action")

    y = device.ask(chosen)
    a = torch.tensor(chosen)
    obs = torch.tensor(y, dtype=D)
    state = add(prefix, a, obs)
    mu = belief(prior, state)
    direct = j.update(full, chosen, y)
    if not np.allclose(mu, direct, rtol=0, atol=j.EPS):
        raise ArithmeticError("posterior mismatch")
    return Decision(
        a,
        obs,
        state,
        torch.from_numpy(mu @ j.CURRENT),
        torch.from_numpy(direct @ j.CURRENT),
    )


class Features(NamedTuple):
    x: torch.Tensor
    h1: torch.Tensor
    h3: torch.Tensor
    s: torch.Tensor

    def batch(self, idx):
        return Features(*(v[idx] for v in self))


def sample(stack, basis, env, p, priors, phase, n):
    idx = j.draw(p, n, env[phase + "_ids"])
    x = j.CHANNEL[idx][:, j.CONTEXT] * j.noise(env[phase + "_read"], (n, 4))
    decisions = {
        k: inspect(
            priors[k],
            x,
            j.Device(idx, env[phase + "_follow"]),
            {"tool": j.ACTIONS[:2], "stop": ()}.get(k, j.ACTIONS),
        )
        for k in METHODS
    }
    world = b.draw(env[phase], basis, n)
    raw = world.visible.report * torch.tensor(j.CURRENT[idx])
    data = d.Inputs(world.visible.x, raw)
    clean = d.route(stack, data)
    factors = torch.stack([decisions[k].mean * raw for k in METHODS], dim=1)
    return (
        Features(data.x, clean.h1, clean.h3, factors),
        world,
        decisions,
        idx,
        clean,
        x,
        data,
    )


def init(env):
    base = b.initialize(env)
    label = {"hidden": "hidden"}
    for name in METHODS:
        label[name] = "native"
        label[name + "_uv"] = "uv"
        label[name + "_input"] = "input"
    return {k: base[v].detach().clone().requires_grad_() for k, v in label.items()}


def scores(stack, t, w):
    hidden = torch.cat(
        [b.residual(t.h1, t.s[:, i], w[k + "_uv"]) for i, k in enumerate(METHODS)]
    )
    parts = b.upper(stack, hidden)[1].chunk(len(METHODS))
    values = {"hidden": m.mixture(t.h3, w["hidden"], t.s[:, 0])}
    for i, k in enumerate(METHODS):
        values[k] = d.linear(parts[i], w[k])
        values[k + "_input"] = m.mixture(t.x, w[k + "_input"], t.s[:, i])
    return values


def train(stack, env, training, validation):
    w = init(env)
    opt = torch.optim.Adam(w.values(), lr=0.03)
    best = {}
    chosen = {}
    x, y = training
    v, z = validation
    for step in range(1, 97):
        begin = (step - 1) * 128 % len(y)
        ix = slice(begin, begin + 128)
        opt.zero_grad(set_to_none=True)
        sum(d.loss(s, y[ix]) for s in scores(stack, x.batch(ix), w).values()).backward()
        opt.step()
        if step in d.CHECKPOINTS:
            with torch.no_grad():
                for k, s in scores(stack, v, w).items():
                    loss = float(d.loss(s, z))
                    if not np.isfinite(loss):
                        raise ArithmeticError("validation loss")
                    if k not in chosen or loss < chosen[k]["loss"]:
                        chosen[k] = {"step": step, "loss": loss}
                        best[k] = w[k].detach().clone()
                        if k in METHODS:
                            best[k + "_uv"] = w[k + "_uv"].detach().clone()
    return best, chosen


@torch.no_grad()
def commit(stack, w, prior, t, records, clean, x, data):
    old = tuple(tuple(v.clone() for v in c) for c in stack.prev)
    joint = records["joint"]
    uv = w["joint_uv"]

    def read(state):
        s = torch.from_numpy(belief(prior, state) @ j.CURRENT) * data.report
        tr = b.route(stack, clean, s, uv)
        score = d.linear(tr.h3, w["joint"])
        return tr, score, f.sign(score)

    base = read(joint.state)
    revised = x.copy()
    revised[:, 0] *= -1
    corrected = add(start(revised), joint.action, joint.reply)
    delta = torch.tensor(2 * revised[:, 0], dtype=D)
    zeros = torch.zeros_like(joint.action)
    incremental = add(joint.state, zeros, delta)
    restored = add(incremental, zeros, -delta)
    reapplied = add(restored, zeros, delta)
    if not all(
        f.equal(a, c)
        for a, c in [
            (corrected, incremental),
            (restored, joint.state),
            (reapplied, corrected),
        ]
    ):
        raise ArithmeticError("record replay")
    alt = read(corrected)
    d.restored(base, read(restored))
    d.restored(alt, read(reapplied))
    values = scores(stack, t, w)
    ref = b.upper(stack, m.transform(clean.h1, joint.direct * data.report, uv))[1]
    values.update(
        direct=d.linear(ref, w["joint"]),
        remove=d.linear(t.h3, w["joint"]),
        inverse=d.linear(b.route(stack, clean, -t.s[:, 0], uv).h3, w["joint"]),
    )
    predictions = {k: f.sign(v) for k, v in values.items()}
    if not f.equal(base[2], predictions["joint"]):
        raise ArithmeticError("replay drift")
    d.check_clean(stack, data, clean)
    f.check(stack.prev, old)
    return predictions, {
        "verified": len(x),
        "changed": int((alt[2] != base[2]).sum()),
        "state_changes": int(
            (alt[0].middle.state != base[0].middle.state).flatten(1).any(1).sum()
        ),
        "direct_errors": int((predictions["joint"] != predictions["direct"]).sum()),
        "direct_max": float((base[1] - values["direct"]).abs().max()),
    }


def grade(pred, world, records, ids):
    q, y = d.reveal(world)
    joint = pred["joint"] == y
    flip = torch.tensor(j.F[ids] < 0)
    masks = {
        "all": torch.ones_like(flip),
        "changed": flip,
        "stable": ~flip,
        "cancel": flip & torch.tensor(j.D0[ids] < 0),
        "sensor0": q == 0,
        "sensor1": q == 1,
    }

    out = {}
    for k, bits in pred.items():
        key = k.removesuffix("_input")
        a = records.get(key, records["joint"]).action
        hit = bits == y
        metrics = {
            "n": torch.ones_like(hit),
            "hit": hit,
            "fixed": joint & ~hit,
            "lost": ~joint & hit,
            "calls": a >= 0,
            "references": a >= 4,
            "net64": 64 * hit.long() - (a >= 0).long(),
        }
        out[k] = {
            name: {label: int(v[mask].sum()) for label, v in metrics.items()}
            for name, mask in masks.items()
        }
    return out


def study(env):
    stack = o.t.make(env["net"])
    basis = d.axes(env["axes"])
    p, priors = learn(env)

    def examples(phase, n):
        t, world, *_ = sample(stack, basis, env, p, priors, phase, n)
        return t, d.reveal(world)[1]

    w, chosen = train(stack, env, examples("train", 1024), examples("valid", 256))
    t, world, records, idx, clean, x, raw = sample(
        stack, basis, env, p, priors, "test", 512
    )
    pred, audit = commit(stack, w, priors["joint"], t, records, clean, x, raw)
    return {
        "seeds": env,
        "chosen": chosen,
        "audit": audit,
        "metrics": grade(pred, world, records, idx),
    }


def combine(rows, group):
    result = {}
    for k in rows[0]["metrics"]:
        items = [r["metrics"][k][group] for r in rows]
        total = {m: sum(v[m] for v in items) for m in items[0]}
        for metric in ("hit", "net64"):
            gap = [
                r["metrics"]["joint"][group][metric] - v[metric]
                for r, v in zip(rows, items, strict=True)
            ]
            total[metric + "_loo"] = sum(gap) - max(gap)
        result[k] = total
    return result


def report():
    rows = [study(env) for env in schedule()]
    return {
        "rows": rows,
        "groups": {k: combine(rows, k) for k in rows[0]["metrics"]["joint"]},
        "note": "Joint minus each arm gives fixed/lost and leave-one-out minima. Net in units of 1/64. Common historical probes are excluded. The command model uses an idealized noiseless-input value.",
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, allow_nan=False))
