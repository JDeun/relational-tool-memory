"""CORALCAT. Learn a reader of the change in h3 after a nonlinear h1 write."""

import json
import math

import rtm_repair_memodaydory_haglet as h
import torch
from torch.nn import functional as F

c, b, d, f, o, D = h.c, h.b, h.d, h.f, h.o, h.D
schedule = h.schedule
WRITERS = ("native", "original", "cue", "cuechange")
DIFFERENCES = ("native", "cuechange")
LEARNED = WRITERS + h.READERS


def draw(seeds, basis, convention, n):
    obs, env = c.draw(seeds, basis[0], convention, n)
    x = obs.reports @ basis + obs.noise
    return h.Signals(x, obs.cue, (x @ basis.T).abs()), env


def known_law(data, basis, convention):
    projections = data.x @ basis.T
    preferred = data.cue ^ convention
    reliability = torch.where(
        torch.arange(2) == preferred[:, None],
        data.x.new_tensor(7 / 8),
        data.x.new_tensor(1 / 2),
    )
    return projections, reliability * projections.tanh().abs()


def initialize(env):
    params = h.initialize(env)
    for dest, src in (("original", "native"), ("cuechange", "cue")):
        for suffix in ("", "_gate", "_uv"):
            params[dest + suffix] = (
                params[src + suffix].detach().clone().requires_grad_()
            )
    return params


def readout(changed, ordinary, head, name):
    if name in DIFFERENCES:
        return d.linear(changed - ordinary, head)
    return d.linear(changed, head)


def path(stack, clean, action, response, params, name="native"):
    hidden = h.write(clean.h1, action, response, params[name + "_uv"])
    cache, changed = b.upper(stack, hidden)
    return d.Trace(clean.low, cache, hidden, changed), readout(
        changed, clean.h3, params[name], name
    )


def direct(stack, clean, action, response, params):
    """Project the clean branch first. Its scalar suffices for subtraction."""
    weight, bias = params["native"][:8], params["native"][8]
    baseline = clean.h3 @ weight
    hidden = h.write(clean.h1, action, response, params["native_uv"], expanded=True)
    cache, changed = b.upper(stack, hidden)
    return d.Trace(clean.low, cache, hidden, changed), (
        changed @ weight - baseline
    ) + bias


def objectives(stack, items, params):
    # Training alone has two action-conditioned outcomes per example.
    data = items.signals
    n = len(data.cue)
    actions = torch.arange(2).repeat(n)
    z = items.response.flatten()
    h1 = items.h1.repeat_interleave(2, 0)
    h3 = items.h3.repeat_interleave(2, 0)
    writes = [h.write(h1, actions, z, params[name + "_uv"]) for name in WRITERS]
    outputs = b.upper(stack, torch.cat(writes))[1].chunk(len(writes), 0)
    logits = {
        name: readout(changed, h3, params[name], name)
        for name, changed in zip(WRITERS, outputs, strict=True)
    }
    both = h.Signals(*(v.repeat_interleave(2, 0) for v in data))
    for name in h.READERS:
        logits[name] = h.read(both, h3, actions, z, params[name], name)
    losses = {}
    for name, value in logits.items():
        costs = F.softplus(-value.reshape(n, 2) * items.y[:, None])
        first = h.log_odds(data, params[name + "_gate"]).sigmoid()
        losses[name] = (first * costs[:, 0] + (1 - first) * costs[:, 1]).mean()
    return losses


@torch.no_grad()
def validate(stack, data, env, params):
    _, clean = h.ordinary(stack, data)
    scores = {}
    for name in LEARNED:
        action = h.choose(data, params[name + "_gate"])
        z = h.Probe(env).ask(action)
        if name in WRITERS:
            scores[name] = path(stack, clean, action, z, params, name)[1]
        else:
            scores[name] = h.read(data, clean.h3, action, z, params[name], name)
    y = env.reveal()[1]
    return {k: float(d.loss(v, y)) for k, v in scores.items()}


def train(stack, seeds, items, validation):
    n = len(items.y)
    if not n or n % d.BATCH:
        raise ValueError("whole batches required")
    if any(v.requires_grad for net in stack.nets for v in net.w.values()):
        raise ValueError("expected a frozen model")
    params = initialize(seeds)
    adam = torch.optim.Adam(list(params.values()), lr=0.03)
    chosen, selected, history = {}, {}, []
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
                    raise ArithmeticError("nonfinite validation loss")
                if name not in chosen or value < chosen[name]["loss"]:
                    chosen[name] = {"step": step, "loss": value}
                    for key, v in params.items():
                        if key == name or key.startswith(name + "_"):
                            selected[key] = v.detach().clone()
    return selected, {
        "chosen": chosen,
        "checkpoints": history,
        "gates": {k: selected[k + "_gate"].tolist() for k in LEARNED},
    }


@torch.no_grad()
def commit(stack, data, env, params, basis, convention):
    old = tuple(tuple(v.clone() for v in cache) for cache in stack.prev)
    inputs, clean = h.ordinary(stack, data)
    actions = {k: h.choose(data, params[k + "_gate"]) for k in LEARNED}
    main = actions["native"]
    actions["inverse"] = 1 - main
    projections, strength = known_law(data, basis, convention)
    actions["oracle"] = strength.argmax(1)
    z = h.Probe(env).ask(main)
    trace, score = path(stack, clean, main, z, params)
    expanded, linear = direct(stack, clean, main, z, params)
    bits = {
        "native": f.sign(score),
        "direct": f.sign(linear),
        "remove": f.sign(readout(clean.h3, clean.h3, params["native"], "native")),
        "oracle_shared": h.known_read(projections, main, z),
    }
    for k in h.READERS:
        bits[k + "_shared"] = f.sign(h.read(data, clean.h3, main, z, params[k], k))
    for name in (
        "original",
        "cue",
        "cuechange",
        "inverse",
        "input",
        "output",
        "oracle",
    ):
        action = actions[name]
        response = h.Probe(env).ask(action)
        if name == "oracle":
            bits[name] = h.known_read(projections, action, response)
        elif name in h.READERS:
            bits[name] = f.sign(
                h.read(data, clean.h3, action, response, params[name], name)
            )
        else:
            writer = "native" if name == "inverse" else name
            variant, raw = path(stack, clean, action, response, params, writer)
            bits[name] = f.sign(raw)
            if name == "original":
                original_effect = d.changes(variant, clean)
    d.check_clean(stack, inputs, clean)
    f.check(stack.prev, old)
    diff = d.changes(trace, expanded)
    diff["score"] = o.error(score, linear)
    return (
        bits,
        actions,
        strength,
        {
            "ordinary_preserved": len(main),
            "probes_per_arm": len(main),
            "write_effect": d.changes(trace, clean),
            "original_effect": original_effect,
            "direct_error": diff,
            "direct_disagreement": int((bits["direct"] != bits["native"]).sum()),
        },
    )


def comparison(bits, graded):
    """Paired contrasts. Positive gaps favor the first named reader."""
    pairs = (
        ("original", "cue"),
        ("native", "cuechange"),
        ("native", "original"),
        ("cuechange", "cue"),
    )
    arms = {}
    for a, b1 in pairs:
        # Binary answers disagree exactly when just one side is correct.
        diff = int((bits[a] != bits[b1]).sum())
        gap = graded[a]["hit"] - graded[b1]["hit"]
        if abs(gap) > diff or (diff + gap) % 2:
            raise ArithmeticError("inconsistent binary counts")
        arms[a + "_vs_" + b1] = {
            "fixed": (diff + gap) // 2,
            "lost": (diff - gap) // 2,
        }
    return {"rows": len(bits["native"]), "arms": arms}


def trial(seeds):
    stack = o.t.make(seeds["net"])
    basis = d.axes(seeds["axes"])
    convention = int(torch.randint(2, (), generator=f.rng(seeds["convention"])))
    training = h.training_examples(
        stack, *draw(seeds["train"], basis, convention, 1024)
    )
    validation = draw(seeds["valid"], basis, convention, 256)
    params, history = train(stack, seeds, training, validation)
    data, env = draw(seeds["test"], basis, convention, 512)
    bits, actions, strength, audit = commit(stack, data, env, params, basis, convention)
    groups = h.grade(data, env, bits, actions, strength)
    groups["comparisons"] = comparison(bits, groups["all"]["arms"])
    return {
        "seeds": seeds,
        "training": history,
        "preferred_at_cue0": convention,
        "audit": audit,
        "groups": groups,
    }


def study(envs):
    rows = [trial(seeds) for seeds in envs]
    groups = d.summary(rows)
    arms = groups["all"]["arms"]
    checks = [r["audit"] for r in rows]
    audit = {
        k: sum(r[k] for r in checks)
        for k in ("ordinary_preserved", "direct_disagreement", "probes_per_arm")
    }
    for tag in ("direct_error", "write_effect", "original_effect"):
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
        "beats_original": min(arms["original"]["gap"], arms["original"]["loo"]) > 0,
        "beats_learned_and_direct": all(
            min(v["gap"], v["loo"]) > 0
            for k, v in arms.items()
            if k not in ("native", "oracle", "oracle_shared")
        ),
        "logical_cost_per_row": {
            "upper_passes": {
                "native": 2,
                "direct": 2,
                "original": 1,
                "cue": 1,
                "cuechange": 2,
                "input": 0,
                "output": 1,
            },
            "clean_reference_fp64_values": {
                "native": 8,
                "direct": 1,
                "original": 0,
                "cue": 0,
                "cuechange": 8,
            },
            "clean_reference_bytes": {"native": 64, "direct": 8},
        },
        "note": "Native reads h3 written minus h3 ordinary. Original reads h3 written. Cue and cuechange use cue-only selectors with original and difference readers respectively. All four train separately. Direct expands the same nonlinear update and subtracts a clean scalar projection before adding the intercept. Removal leaves only the intercept. Inverse probes the opposite device. Oracle knows the signed axes and measurement law. Shared reuses native action and response. Known expected hits use a uniform delayed question and the optimal reader. Positive gaps favor native except in comparisons where they favor the first named path. Logical costs count layers 2 and 3 and the minimum uncompressed clean reference for these evaluation orders. Joint testing also retains traces for audits. No runtime or RSS claim.",
    }


if __name__ == "__main__":
    o.t.setup()
    print(
        json.dumps(
            study(schedule(2904001)),
            sort_keys=True,
            allow_nan=False,
            separators=(",", ":"),
        )
    )
