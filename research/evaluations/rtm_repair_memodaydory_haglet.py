"""HAGLET. One calibration after seeing two noisy reports and their strengths.

Only the known-law comparator gets signed projection axes and the reliability
convention. Every learned selector sees the cue, and (except for the cue-only
ablation) the two unsigned strengths. Only final logistic losses are trained.
"""

import json
import math
from typing import NamedTuple

import rtm_repair_memodaydory_crappie as c
import torch
from torch.nn import functional as F

b, d, f, o, D = c.b, c.d, c.f, c.o, c.D
AMPLITUDE = 5 / 4
WRITERS = ("native", "cue")
READERS = ("input", "output")
LEARNED = WRITERS + READERS
schedule = c.schedule


class Signals(NamedTuple):
    x: torch.Tensor
    cue: torch.Tensor
    strength: torch.Tensor

    def batch(self, index):
        return Signals(*(v[index] for v in self))


def draw(seeds, basis, convention, n):
    obs, env = c.draw(seeds, basis[0], convention, n)
    x = AMPLITUDE * (obs.reports @ basis) + obs.noise
    return Signals(x, obs.cue, (x @ basis.T).abs()), env


class Probe(c.Probe):
    def ask(self, action):
        if self.used:
            raise RuntimeError("only one calibration per row")
        if (
            action.shape != self.env.useful.shape
            or action.dtype != torch.long
            or not ((action == 0) | (action == 1)).all()
        ):
            raise ValueError("one binary action required")
        self.used = True
        polarity = self.env.polarity.gather(1, action[:, None]).squeeze(1)
        error = c.instrument_error(self.env.instrument, action)
        limit = torch.where(action == self.env.useful, 1, 4)
        return polarity * (1 - 2 * (error < limit).to(D))


def ordinary(stack, data):
    # A zero placeholder prevents any pre-intervention access to responses.
    inputs = d.Inputs(data.x, data.x.new_zeros(len(data.cue)))
    return inputs, d.route(stack, inputs)


def known_law(data, basis, convention):
    projections = data.x @ basis.T
    preferred = data.cue ^ convention
    reliability = torch.where(
        torch.arange(2) == preferred[:, None],
        projections.new_tensor(7 / 8),
        projections.new_tensor(1 / 2),
    )
    strength = reliability * (AMPLITUDE * projections).tanh().abs()
    return projections, strength


def known_read(projections, action, response):
    projected = projections.gather(1, action[:, None]).squeeze(1)
    return f.sign(projected) * response.long()


def initialize(env):
    params = {}
    # Each writer has its own action-specific nonlinear rank-one paths.
    # Readers get separate affine functions for each action plus the cue
    # and strengths, with response parity factored out of the score.
    g = f.rng(env["uv"])
    writers = 0.05 * f.rand(g, 2, 2, 8)
    heads = 0.05 * f.rand(f.rng(env["single"]), 9)
    readouts = 0.05 * f.rand(f.rng(env["pair"]), 2, 12)
    for name in LEARNED:
        params[name + "_gate"] = torch.zeros(2 if name == "cue" else 3, dtype=D)
        if name in WRITERS:
            params[name] = heads.clone()
            params[name + "_uv"] = writers.clone()
        else:
            params[name] = readouts.clone()
    return {name: v.requires_grad_() for name, v in params.items()}


def log_odds(data, gate):
    intercept = gate[:2][data.cue]
    if gate.numel() == 2:
        return intercept
    # A fixed monotone, saturating transform of the unsigned measurements.
    # Neither the true amplitude nor the probe rates are learned inputs.
    level = data.strength.tanh().clamp_min(1e-12).log()
    return intercept + gate[2] * (level[:, 0] - level[:, 1])


def choose(data, gate):
    odds = log_odds(data, gate)
    if not torch.isfinite(odds).all():
        raise ArithmeticError("nonfinite selector")
    return (odds < 0).long()


def write(h, action, response, weights, expanded=False):
    u, v = weights[action].unbind(1)
    if expanded:
        # Apply the same nonlinear rule as an explicit batch of small
        # conditional feed-forward networks using matrix multiplications.
        z = torch.bmm(u[:, None, :], h[:, :, None]).tanh()
        delta = torch.bmm(v[:, :, None], z).squeeze(2)
        return h + response[:, None] * delta
    return h + (response * (h * u).sum(1).tanh())[:, None] * v


def read(data, h3, action, response, head, name):
    features = data.x if name == "input" else h3
    cue = (1 - 2 * data.cue).to(D)
    x = torch.cat(
        [features, data.strength, cue[:, None], torch.ones_like(cue[:, None])], 1
    )
    return response * (x * head[action]).sum(1)


def path(stack, clean, action, response, params, name="native", expanded=False):
    h = write(clean.h1, action, response, params[name + "_uv"], expanded)
    cache, h3 = b.upper(stack, h)
    return d.Trace(clean.low, cache, h, h3), d.linear(h3, params[name])


class Examples(NamedTuple):
    signals: Signals
    h1: torch.Tensor
    h3: torch.Tensor
    response: torch.Tensor
    y: torch.Tensor

    def batch(self, index):
        return Examples(self.signals.batch(index), *(v[index] for v in self[1:]))


@torch.no_grad()
def training_examples(stack, data, env):
    _, clean = ordinary(stack, data)
    # Only training integrates over the two independent one-probe branches.
    responses = [Probe(env).ask(torch.full_like(data.cue, j)) for j in (0, 1)]
    return Examples(
        data, clean.h1, clean.h3, torch.stack(responses, 1), env.reveal()[1]
    )


def objectives(stack, items, params):
    data = items.signals
    n = len(data.cue)
    actions = torch.arange(2).repeat(n)
    z = items.response.flatten()
    h1 = items.h1.repeat_interleave(2, 0)
    writes = [write(h1, actions, z, params[name + "_uv"]) for name in WRITERS]
    h3 = b.upper(stack, torch.cat(writes))[1].chunk(len(WRITERS), 0)
    logits = {
        name: d.linear(h, params[name]) for name, h in zip(WRITERS, h3, strict=True)
    }
    both = Signals(*(v.repeat_interleave(2, 0) for v in data))
    for name in READERS:
        logits[name] = read(
            both, items.h3.repeat_interleave(2, 0), actions, z, params[name], name
        )
    losses = {}
    for name, value in logits.items():
        cost = F.softplus(-value.reshape(n, 2) * items.y[:, None])
        first = log_odds(data, params[name + "_gate"]).sigmoid()
        losses[name] = (first * cost[:, 0] + (1 - first) * cost[:, 1]).mean()
    return losses


@torch.no_grad()
def validate(stack, data, env, params):
    _, clean = ordinary(stack, data)
    values = {}
    for name in LEARNED:
        action = choose(data, params[name + "_gate"])
        response = Probe(env).ask(action)
        if name in WRITERS:
            values[name] = path(stack, clean, action, response, params, name)[1]
        else:
            values[name] = read(data, clean.h3, action, response, params[name], name)
    y = env.reveal()[1]
    return {k: float(d.loss(v, y)) for k, v in values.items()}


def train(stack, seeds, items, validation):
    n = len(items.y)
    if not n or n % d.BATCH:
        raise ValueError("whole batches required")
    if any(v.requires_grad for net in stack.nets for v in net.w.values()):
        raise ValueError("frozen model required")
    params = initialize(seeds)
    adam = torch.optim.Adam(list(params.values()), lr=0.03)
    selected, chosen, history = {}, {}, []
    for step in range(1, max(d.CHECKPOINTS) + 1):
        start = (step - 1) * d.BATCH % n
        batch = items.batch(slice(start, start + d.BATCH))
        adam.zero_grad(set_to_none=True)
        sum(objectives(stack, batch, params).values()).backward()
        adam.step()
        if step in d.CHECKPOINTS:
            losses = validate(stack, *validation, params)
            history.append({"step": step, "loss": losses})
            for name, value in losses.items():
                if not math.isfinite(value):
                    raise ArithmeticError("validation loss")
                if name not in chosen or value < chosen[name]["loss"]:
                    chosen[name] = {"step": step, "loss": value}
                    for k, v in params.items():
                        if k == name or k.startswith(name + "_"):
                            selected[k] = v.detach().clone()
    return selected, {
        "checkpoints": history,
        "chosen": chosen,
        "gates": {k: selected[k + "_gate"].tolist() for k in LEARNED},
    }


@torch.no_grad()
def commit(stack, data, env, params, basis, convention):
    old = tuple(tuple(v.clone() for v in cache) for cache in stack.prev)
    inputs, clean = ordinary(stack, data)
    actions = {k: choose(data, params[k + "_gate"]) for k in LEARNED}
    main = actions["native"]
    actions["inverse"] = 1 - main
    # Oracle parameters do not enter the learned selectors or readers.
    projections, strength = known_law(data, basis, convention)
    actions["oracle"] = strength.argmax(1)
    z = Probe(env).ask(main)
    trace, scores = path(stack, clean, main, z, params)
    expanded, direct = path(stack, clean, main, z, params, expanded=True)
    bits = {
        "native": f.sign(scores),
        "direct": f.sign(direct),
        "remove": f.sign(d.linear(clean.h3, params["native"])),
        "oracle_shared": known_read(projections, main, z),
    }
    for name in READERS:
        bits[name + "_shared"] = f.sign(
            read(data, clean.h3, main, z, params[name], name)
        )
    for name in ("cue", "inverse", "input", "output", "oracle"):
        action = actions[name]
        response = Probe(env).ask(action)
        if name == "oracle":
            bits[name] = known_read(projections, action, response)
        elif name in READERS:
            bits[name] = f.sign(
                read(data, clean.h3, action, response, params[name], name)
            )
        else:
            writer = "native" if name == "inverse" else name
            bits[name] = f.sign(path(stack, clean, action, response, params, writer)[1])
    d.check_clean(stack, inputs, clean)
    f.check(stack.prev, old)
    diff = d.changes(trace, expanded)
    diff["score"] = o.error(scores, direct)
    return (
        bits,
        actions,
        strength,
        {
            "ordinary_preserved": len(main),
            "probes_per_arm": len(main),
            "write_effect": d.changes(trace, clean),
            "direct_error": diff,
            "direct_disagreement": int((bits["direct"] != bits["native"]).sum()),
        },
    )


def grade(data, env, bits, actions, strength):
    q, y = env.reveal()
    main = actions["native"]
    best = actions["oracle"]
    ref = bits["native"] == y
    masks = {
        "all": torch.ones_like(q, dtype=torch.bool),
        "cue0": data.cue == 0,
        "cue1": data.cue == 1,
        "question0": q == 0,
        "question1": q == 1,
        "selected_queried": main == q,
        "other_queried": main != q,
        "override": best != env.useful,
        "follow_cue": best == env.useful,
        "optimal": main == best,
        "suboptimal": main != best,
    }
    rows = {}
    for group, mask in masks.items():
        arms = {}
        for k, value in bits.items():
            a = actions.get(k, main)
            ok = value == y
            arms[k] = {
                "hit": int((mask & ok).sum()),
                "fixed": int((mask & ref & ~ok).sum()),
                "lost": int((mask & ~ref & ok).sum()),
                "different": int((mask & (value != bits["native"])).sum()),
                "first": int((mask & (a == 0)).sum()),
                "preferred": int((mask & (a == env.useful)).sum()),
                "optimal_action": int((mask & (a == best)).sum()),
                "oracle_bit": int((mask & (value == bits["oracle"])).sum()),
            }
            if group == "all":
                # Question-conditioned subsets no longer obey the uniform law.
                certainty = strength.gather(1, a[:, None]).squeeze(1)
                arms[k]["known_expected_hits_for_action"] = float(
                    (0.5 + 0.25 * certainty).sum()
                )
        rows[group] = {"rows": int(mask.sum()), "arms": arms}
    return rows


def trial(seeds):
    stack = o.t.make(seeds["net"])
    basis = d.axes(seeds["axes"])
    convention = int(torch.randint(2, (), generator=f.rng(seeds["convention"])))
    training = training_examples(stack, *draw(seeds["train"], basis, convention, 1024))
    validation = draw(seeds["valid"], basis, convention, 256)
    params, history = train(stack, seeds, training, validation)
    data, env = draw(seeds["test"], basis, convention, 512)
    bits, actions, strength, audit = commit(stack, data, env, params, basis, convention)
    return {
        "seeds": seeds,
        "training": history,
        "preferred_at_cue0": convention,
        "groups": grade(data, env, bits, actions, strength),
        "audit": audit,
    }


def study(envs):
    rows = [trial(env) for env in envs]
    groups = d.summary(rows)
    arms = groups["all"]["arms"]
    checks = [r["audit"] for r in rows]
    audit = {
        k: sum(r[k] for r in checks)
        for k in ("ordinary_preserved", "direct_disagreement", "probes_per_arm")
    }
    for tag in ("direct_error", "write_effect"):
        audit[tag] = {
            k: {
                "maximum": max(r[tag][k]["maximum"] for r in checks),
                "changed": sum(r[tag][k]["changed"] for r in checks),
            }
            for k in checks[0][tag]
        }
    return {
        "rows": rows,
        "groups": groups,
        "audit": audit,
        "change_threshold": o.TOL,
        "beats_cue": min(arms["cue"]["gap"], arms["cue"]["loo"]) > 0,
        "beats_learned_and_direct": all(
            min(v["gap"], v["loo"]) > 0
            for k, v in arms.items()
            if k not in ("native", "oracle", "oracle_shared")
        ),
        "note": "Only oracle and oracle_shared know the signed axes and error law. All learned gates except cue use unsigned measured strengths and cue. Cue trains an independent writer. Input and output receive cue, strengths, selected action and response. Shared reuses the native action and response. Direct expands the same action-specific tanh update using matrix products. Oracle_bit counts agreements with the known-law decision. Known expected hits assume an optimal reader for each chosen action and an independent uniform question. This is not measured accuracy. Positive gaps and leave-one-network-out minima favor native. Paired arms use one probe each and retain one sign before the question.",
    }


if __name__ == "__main__":
    o.t.setup()
    print(
        json.dumps(
            study(schedule(2902001)),
            sort_keys=True,
            allow_nan=False,
            separators=(",", ":"),
        )
    )
