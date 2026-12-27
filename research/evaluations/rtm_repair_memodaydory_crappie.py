"""CRAPPIE. Choose one report, probe its instrument and commit one bit.

Each record contains two independent event signs. Each is reported through
its own unknown random polarity. Only the instrument indicated by a noisy
world's reliability convention returns a useful calibration. The convention
changes between randomly wired networks. The selector sees the cue alone.
The downstream reader sees a noisy embedding of just the retained report
and the selected instrument's reply. No question or target reaches either.
"""

import json
import math
import random
from typing import NamedTuple

import rtm_repair_memodaydory_bowfin as b
import torch
from torch.nn import functional as F

d, f, o, D = b.d, b.f, b.o, b.D
LEARNED = ("native", "input", "output")
FIELDS = ("answers", "polarity", "cue", "noise", "instrument", "question")


def schedule(base, count=8):
    rows = []
    ids = []
    for start in range(base, base + 100 * count, 100):
        env = b.schedule(start, 1)[0]
        env["convention"] = start + 5
        for i, key in enumerate(("train", "valid", "test"), 1):
            env[key] = {k: start + 10 * i + j for j, k in enumerate(FIELDS)}
        for item in env.values():
            ids.extend(item.values() if isinstance(item, dict) else (item,))
        rows.append(env)
    if len(ids) != len(set(ids)) or not all(base <= v < base + 1000 for v in ids):
        raise ValueError("seed overlaps")
    return rows


class Events(NamedTuple):
    reports: torch.Tensor
    cue: torch.Tensor
    noise: torch.Tensor
    axis: torch.Tensor

    def retain(self, action):
        chosen = self.reports.gather(1, action[:, None])
        return self.noise + 2 * chosen * self.axis


class Environment(NamedTuple):
    signs: torch.Tensor
    polarity: torch.Tensor
    useful: torch.Tensor
    instrument: int
    question: int

    def reveal(self):
        q = torch.randint(2, (len(self.signs),), generator=f.rng(self.question))
        return q, self.signs.gather(1, q[:, None]).squeeze(1)


def draw(seeds, axis, convention, n):
    def bits(key, *shape):
        return torch.randint(2, (n, *shape), generator=f.rng(seeds[key]))

    signs = (1 - 2 * bits("answers", 2)).to(D)
    polarity = (1 - 2 * bits("polarity", 2)).to(D)
    cue = bits("cue")
    env = Environment(
        signs, polarity, cue ^ convention, seeds["instrument"], seeds["question"]
    )
    data = Events(signs * polarity, cue, f.rand(f.rng(seeds["noise"]), n, 8), axis)
    return data, env


def instrument_error(seed, action):
    """Independent reproducible streams for only the queried row/device pairs.

    The same pair in separate matched arms sees the same outcome. No vector
    of counterfactual replies is generated and then indexed during evaluation.
    """
    return torch.tensor(
        [
            random.Random((seed << 32) | (i << 1) | a).randrange(16)
            for i, a in enumerate(action.tolist())
        ]
    )


class Probe:
    """One independent evaluator per arm. A second request is invalid."""

    def __init__(self, env):
        self.env = env
        self.used = False

    def ask(self, action):
        if self.used:
            raise RuntimeError("already probed")
        if (
            action.shape != self.env.useful.shape
            or action.dtype != torch.long
            or not ((action == 0) | (action == 1)).all()
        ):
            raise ValueError("one binary choice per row")
        self.used = True
        device = self.env.polarity.gather(1, action[:, None]).squeeze(1)
        draw = instrument_error(self.env.instrument, action)
        threshold = torch.where(action == self.env.useful, 1, 8)
        return device * (1 - 2 * (draw < threshold).to(D))


def observe(events, probe, action):
    x = events.retain(action)
    return d.Inputs(x, probe.ask(action))


def initialize(env):
    init = b.initialize(env)
    params = {
        "native": init["native"],
        "uv": init["uv"],
        "input": init["input"],
        "output": init["hidden"],
    }
    # Two free log odds, one per cue. All constant and contingent policies
    # are representable. No supervision from the usefulness indicator.
    for name in LEARNED:
        params[name + "_policy"] = torch.zeros(2, dtype=D, requires_grad=True)
    return params


def choose(cue, policy):
    if not torch.isfinite(policy).all():
        raise ArithmeticError("nonfinite selector")
    return (policy[cue] < 0).long()


class Examples(NamedTuple):
    x: torch.Tensor
    response: torch.Tensor
    h1: torch.Tensor
    h3: torch.Tensor
    cue: torch.Tensor
    y: torch.Tensor

    def batch(self, index):
        return Examples(*(v[index] for v in self))


@torch.no_grad()
def training_examples(stack, events, env):
    """The sole two-choice expansion, used to integrate training loss."""
    arms = [observe(events, Probe(env), torch.full_like(events.cue, j)) for j in (0, 1)]
    x = torch.stack([a.x for a in arms], 1)
    z = torch.stack([a.report for a in arms], 1)
    clean = d.route(stack, d.Inputs(x.flatten(0, 1), z.flatten()))
    return Examples(
        x,
        z,
        clean.h1.reshape_as(x),
        clean.h3.reshape_as(x),
        events.cue,
        env.reveal()[1],
    )


def expected_loss(logits, cue, policy, y):
    costs = F.softplus(-logits.reshape(-1, 2) * y[:, None])
    first = torch.sigmoid(policy[cue])
    return (first * costs[:, 0] + (1 - first) * costs[:, 1]).mean()


def objectives(stack, data, params):
    z = data.response.flatten()
    h = b.residual(data.h1.flatten(0, 1), z, params["uv"])
    logits = {
        "native": d.linear(b.upper(stack, h)[1], params["native"]),
        "input": d.conditional(data.x.flatten(0, 1), z, params["input"]),
        "output": d.conditional(data.h3.flatten(0, 1), z, params["output"]),
    }
    return {
        k: expected_loss(v, data.cue, params[k + "_policy"], data.y)
        for k, v in logits.items()
    }


def control(stack, sample, params, name):
    feature = sample.x if name == "input" else d.route(stack, sample).h3
    return d.conditional(feature, sample.report, params[name])


@torch.no_grad()
def validate(stack, events, env, params):
    values = {}
    for name in LEARNED:
        action = choose(events.cue, params[name + "_policy"])
        sample = observe(events, Probe(env), action)
        if name == "native":
            clean = d.route(stack, sample)
            values[name] = b.replay(stack, clean, sample.report, params)[1]
        else:
            values[name] = control(stack, sample, params, name)
    target = env.reveal()[1]
    return {k: float(d.loss(v, target)) for k, v in values.items()}


def train(stack, seeds, examples, validation):
    if any(v.requires_grad for net in stack.nets for v in net.w.values()):
        raise ValueError("frozen model required")
    n = len(examples.y)
    if not n or n % d.BATCH:
        raise ValueError("whole batches required")
    params = initialize(seeds)
    adam = torch.optim.Adam(list(params.values()), lr=0.03)
    chosen, selected, history = {}, {}, []
    for step in range(1, max(d.CHECKPOINTS) + 1):
        start = (step - 1) * d.BATCH % n
        batch = examples.batch(slice(start, start + d.BATCH))
        adam.zero_grad(set_to_none=True)
        sum(objectives(stack, batch, params).values()).backward()
        adam.step()
        if step in d.CHECKPOINTS:
            losses = validate(stack, *validation, params)
            history.append({"step": step, "loss": losses})
            for name, value in losses.items():
                if not math.isfinite(value):
                    raise ArithmeticError("nonfinite validation loss")
                if name not in chosen or value < chosen[name]["loss"]:
                    chosen[name] = {"step": step, "loss": value}
                    keys = [name, name + "_policy"]
                    if name == "native":
                        keys.append("uv")
                    for k in keys:
                        selected[k] = params[k].detach().clone()
    return selected, {
        "chosen": chosen,
        "checkpoints": history,
        "first_probability_by_cue": {
            name: selected[name + "_policy"].sigmoid().tolist() for name in LEARNED
        },
    }


@torch.no_grad()
def commit(stack, events, env, params):
    """Each policy is sealed before opening its own matched instrument."""
    old = tuple(tuple(v.clone() for v in c) for c in stack.prev)
    actions = {k: choose(events.cue, params[k + "_policy"]) for k in LEARNED}
    main = actions["native"]
    actions.update(
        first=torch.zeros_like(main), second=torch.ones_like(main), inverse=1 - main
    )
    data = observe(events, Probe(env), main)
    clean = d.route(stack, data)
    native, score, bit = b.replay(stack, clean, data.report, params)
    direct = b.route(stack, clean, data.report, params["uv"], direct=True)
    expanded = d.linear(direct.h3, params["native"])
    # Direct expansion, removal and policy-matched readouts reuse the
    # selected observation. None may query a second outcome.
    bits = {
        "native": bit,
        "direct": f.sign(expanded),
        "remove": f.sign(d.linear(clean.h3, params["native"])),
        "input_shared": f.sign(d.conditional(data.x, data.report, params["input"])),
        "output_shared": f.sign(d.conditional(clean.h3, data.report, params["output"])),
    }
    for name in ("first", "second", "inverse", "input", "output"):
        sample = observe(events, Probe(env), actions[name])
        if name in ("input", "output"):
            bits[name] = f.sign(control(stack, sample, params, name))
        else:
            trace = d.route(stack, sample)
            bits[name] = b.replay(stack, trace, sample.report, params)[2]
    d.check_clean(stack, data, clean)
    f.check(stack.prev, old)
    diff = d.changes(native, direct)
    diff["score"] = o.error(score, expanded)
    return (
        bits,
        actions,
        {
            "write_effect": d.changes(native, clean),
            "direct_error": diff,
            "ordinary_preserved": len(bit),
            "direct_disagreement": int((bits["direct"] != bit).sum()),
            "probes_per_arm": len(bit),
        },
    )


def grade(events, env, bits, actions):
    q, y = env.reveal()
    main = actions["native"]
    first = main == 0
    good = main == env.useful
    correct = bits["native"] == y
    masks = {
        "all": torch.ones_like(first),
        "cue0": events.cue == 0,
        "cue1": events.cue == 1,
        "useful0": env.useful == 0,
        "useful1": env.useful == 1,
        "question0": q == 0,
        "question1": q == 1,
        "selected_queried": main == q,
        "other_queried": main != q,
        "useful_selected": good,
        "weak_selected": ~good,
    }
    result = {}
    for group, mask in masks.items():
        arms = {}
        for name, value in bits.items():
            a = actions.get(name, main)
            ok = value == y
            arms[name] = {
                "hit": int((mask & ok).sum()),
                "fixed": int((mask & correct & ~ok).sum()),
                "lost": int((mask & ~correct & ok).sum()),
                "first": int((mask & (a == 0)).sum()),
                "useful": int((mask & (a == env.useful)).sum()),
                "different": int((mask & (bits["native"] != value)).sum()),
            }
        result[group] = {"rows": int(mask.sum()), "arms": arms}
    return result


def trial(seeds):
    stack = o.t.make(seeds["net"])
    axis = d.axes(seeds["axes"])[0]
    convention = int(torch.randint(2, (), generator=f.rng(seeds["convention"])))
    examples = training_examples(stack, *draw(seeds["train"], axis, convention, 1024))
    validation = draw(seeds["valid"], axis, convention, 256)
    params, history = train(stack, seeds, examples, validation)
    events, env = draw(seeds["test"], axis, convention, 512)
    bits, actions, audit = commit(stack, events, env, params)
    return {
        "seeds": seeds,
        "training": history,
        "useful_at_cue0": convention,
        "groups": grade(events, env, bits, actions),
        "audit": audit,
    }


def study(envs):
    rows = [trial(seeds) for seeds in envs]
    checks = [r["audit"] for r in rows]
    audit = {
        k: sum(r[k] for r in checks)
        for k in ("ordinary_preserved", "direct_disagreement", "probes_per_arm")
    }
    for tag in ("direct_error", "write_effect"):
        audit[tag] = {
            name: {
                "maximum": max(r[tag][name]["maximum"] for r in checks),
                "changed": sum(r[tag][name]["changed"] for r in checks),
            }
            for name in checks[0][tag]
        }
    groups = d.summary(rows)
    arms = groups["all"]["arms"]
    return {
        "rows": rows,
        "groups": groups,
        "audit": audit,
        "change_threshold": o.TOL,
        "beats_inverse": min(arms["inverse"]["gap"], arms["inverse"]["loo"]) > 0,
        "beats_all": all(
            min(v["gap"], v["loo"]) > 0 for k, v in arms.items() if k != "native"
        ),
        "note": "Two independent signs and device polarities per row. Cue XOR a per-network convention identifies the device with error 1/16 instead of 1/2. A hard choice retains one masked sign, embedded at amplitude 2 with standard Gaussian noise. The probe estimates its device polarity. The chosen sign alone after prediction is retained before the uniform question. Two separate training branches integrate final logistic loss, each with one probe. Validation and test use one hard choice per arm. First, second and inverse retain the native reader. Input and output train their own selector and conditional heads. Shared reuses their heads with native selection. Direct uses I +/- v u^T after layer 1. Positive gaps and leave-one-environment-out minima favor native. Arm outcomes are paired. No 4B resource inference.",
    }


if __name__ == "__main__":
    o.t.setup()
    print(
        json.dumps(
            study(schedule(2901001)),
            sort_keys=True,
            allow_nan=False,
            separators=(",", ":"),
        )
    )
