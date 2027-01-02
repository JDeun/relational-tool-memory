"""SAWTOOTH. Learn report reliability from a sequence of tagged observations."""

import json
import math
from typing import NamedTuple

import rtm_repair_memodaydory_bowfin as b
import torch
from torch.nn import functional as F

d, f, o, D = b.d, b.f, b.o, b.D
SPLITS = ("train", "valid", "test")
LEARNED = ("native", "input", "hidden")
RESIDUAL = ("native", "majority", "posterior")
TRAINED = (*LEARNED, "majority", "posterior")


def schedule(base, count=8):
    rows = b.schedule(base, count)
    ids = []
    for env in rows:
        env["history"] = {split: env["net"] + i for i, split in enumerate(SPLITS, 41)}
        env["encoder"] = env["net"] + 44
        for part in env.values():
            ids.extend(part.values() if isinstance(part, dict) else (part,))
    if len(ids) != len(set(ids)) or not all(base <= k < base + 1000 for k in ids):
        raise ValueError("seed collision")
    return rows


class History(NamedTuple):
    device: torch.Tensor
    value: torch.Tensor

    def reverse(self):
        return History(self.device.flip(1), self.value.flip(1))

    def edit(self, index=0):
        v = self.value.clone()
        v[:, index] *= -1
        return History(self.device, v)


def draw(env, basis, split, n):
    world = b.draw(env[split], basis, n)
    g = f.rng(env["history"][split])

    def polarity(k, *shape):
        return (1 - 2 * (torch.randint(k, (n, *shape), generator=g) == 0).long()).to(D)

    latent = polarity(2)
    switches = torch.stack((polarity(4), polarity(16)), 1)
    devices = torch.tensor([0, 0, 0, 1, 1]).expand(n, -1)
    values = latent[:, None] * switches.gather(1, devices) * polarity(8, 5)
    visible = d.Inputs(world.visible.x, latent * world.visible.report)
    # Neither the polarity nor the device switches are returned to any learner.
    return world._replace(visible=visible), History(devices, values)


def counts(history):
    positive, negative = [], []
    for device in (0, 1):
        rows = history.device == device
        positive.append((rows & (history.value == 1)).sum(1))
        negative.append((rows & (history.value == -1)).sum(1))
    return torch.stack(positive, 1), torch.stack(negative, 1)


def posterior(history):
    """Integrate one fixed switch per device, not one switch per reading."""
    plus, minus = counts(history)
    # Uniform L. With rates 1/4 and 1/16 the two positive odds are 3 and 15.
    odds = torch.tensor([3, 15])
    a, bad = 7**plus, 7**minus
    p = (odds * a + bad).prod(1)
    m = (odds * bad + a).prod(1)
    return (p - m).to(D) / (p + m).to(D)


def consensus(history):
    positive, negative = counts(history)
    a, both = (positive - negative).sign().unbind(1)
    if (a == 0).any():
        raise ValueError("device 0 must have an odd number of observations")
    return {"agree": a * both > 0, "conflict": a * both < 0, "tie": both == 0}


class Features(NamedTuple):
    x: torch.Tensor
    report: torch.Tensor
    h1: torch.Tensor
    h3: torch.Tensor
    tokens: torch.Tensor
    majority: torch.Tensor
    posterior: torch.Tensor

    def batch(self, index):
        return Features(*(v[index] for v in self))


def prepare(data, history, clean):
    value = history.value[..., None]
    # The last component multiplies the bias row of the recurrent matrix.
    inputs = torch.cat(
        (F.one_hot(history.device, 2).to(D), value, torch.ones_like(value)), 2
    )
    return Features(
        data.x,
        data.report,
        clean.h1,
        clean.h3,
        inputs,
        history.value.sum(1).sign(),
        posterior(history),
    )


def encode(tokens, params):
    """37 trainable values: an 8x4 affine update, then four weights and a bias."""
    hidden = tokens.new_zeros(len(tokens), 4)
    matrix = params[:32].reshape(8, 4)
    for obs in tokens.unbind(1):
        hidden = torch.tanh(torch.cat((hidden, obs), 1) @ matrix)
    trust = torch.tanh(hidden @ params[32:36] + params[36])
    return hidden, trust


def initialize(env):
    initial = b.initialize(env)
    encoder = 0.1 * f.rand(f.rng(env["encoder"]), 37)
    params = {}
    for name in TRAINED:
        params[name] = initial["native" if name in RESIDUAL else name]
        if name in LEARNED:
            params[name + "_encoder"] = encoder
        if name in RESIDUAL:
            params[name + "_uv"] = initial["uv"]
    return {k: v.detach().clone().requires_grad_() for k, v in params.items()}


def mixture(x, heads, s):
    return ((1 + s) * d.linear(x, heads[0]) + (1 - s) * d.linear(x, heads[1])) / 2


def transform(h, s, uv):
    """Dense expansion with continuous s. A sign lookup would be incorrect."""
    u, v = uv
    matrix = torch.eye(8, dtype=D) + s[:, None, None] * torch.outer(v, u)
    return torch.bmm(matrix, h[:, :, None]).squeeze(-1)


def scores(stack, features, params):
    # The fixed posterior and majority never enter any learned encoder.
    factors = {k: encode(features.tokens, params[k + "_encoder"])[1] for k in LEARNED}
    factors.update(majority=features.majority, posterior=features.posterior)
    s = {k: v * features.report for k, v in factors.items()}
    result = {
        "input": mixture(features.x, params["input"], s["input"]),
        "hidden": mixture(features.h3, params["hidden"], s["hidden"]),
    }
    # Concatenating independent batches shares no parameters or attention state.
    changed = torch.cat(
        [b.residual(features.h1, s[k], params[k + "_uv"]) for k in RESIDUAL]
    )
    outputs = b.upper(stack, changed)[1].chunk(len(RESIDUAL), dim=0)
    for name, out in zip(RESIDUAL, outputs, strict=True):
        result[name] = d.linear(out, params[name])
    return result


def train(stack, env, training, validation):
    feats, y = training
    check, target = validation
    if not len(y) or len(y) % d.BATCH:
        raise ValueError("whole cyclic mini-batches required")
    if any(v.requires_grad for net in stack.nets for v in net.w.values()):
        raise ValueError("unfrozen backbone")
    params = initialize(env)
    adam = torch.optim.Adam(list(params.values()), lr=0.03)
    chosen, selected, losses = {}, {}, []
    for step in range(1, max(d.CHECKPOINTS) + 1):
        offset = (step - 1) * d.BATCH % len(y)
        ix = slice(offset, offset + d.BATCH)
        adam.zero_grad(set_to_none=True)
        logits = scores(stack, feats.batch(ix), params)
        sum(d.loss(logit, y[ix]) for logit in logits.values()).backward()
        adam.step()
        if step in d.CHECKPOINTS:
            with torch.no_grad():
                values = scores(stack, check, params)
                row = {
                    name: float(d.loss(value, target)) for name, value in values.items()
                }
                for name, value in row.items():
                    if not math.isfinite(value):
                        raise ArithmeticError("invalid validation loss")
                    if name not in chosen or value < chosen[name]["loss"]:
                        chosen[name] = {"step": step, "loss": value}
                        for k, v in params.items():
                            if k == name or k.startswith(name + "_"):
                                selected[k] = v.detach().clone()
                losses.append({"step": step, "loss": row})
    return selected, {"chosen": chosen, "checkpoints": losses}


class Read(NamedTuple):
    hidden: torch.Tensor
    s: torch.Tensor
    trace: d.Trace
    score: torch.Tensor
    bit: torch.Tensor


def replay(stack, clean, features, params):
    hidden, trust = encode(features.tokens, params["native_encoder"])
    s = trust * features.report
    trace = b.route(stack, clean, s, params["native_uv"])
    score = d.linear(trace.h3, params["native"])
    return Read(hidden, s, trace, score, f.sign(score))


def restored(before, after):
    if not f.equal(before.hidden, after.hidden) or not f.equal(before.s, after.s):
        raise ArithmeticError("encoder replay")
    d.restored(before[2:], after[2:])


def infer(stack, clean, feats, params):
    native = replay(stack, clean, feats, params)
    uv = params["native_uv"]
    head = params["native"]
    scores_by_arm = scores(stack, feats, params)
    if not f.equal(f.sign(scores_by_arm["native"]), native.bit):
        raise ArithmeticError("batched and separate reads disagree")
    scores_by_arm["native"] = native.score
    h = transform(clean.h1, native.s, uv)
    cache, h3 = b.upper(stack, h)
    direct = d.Trace(clean.low, cache, h, h3)
    scores_by_arm["direct"] = d.linear(h3, head)
    scores_by_arm["remove"] = d.linear(clean.h3, head)
    scores_by_arm["inverse"] = d.linear(b.route(stack, clean, -native.s, uv).h3, head)
    # A simultaneous reorientation leaves the write unchanged.
    other = torch.stack((uv[0], -uv[1]))
    if not f.equal(native.trace.h1, b.residual(clean.h1, -native.s, other)):
        raise ArithmeticError("joint sign symmetry")
    diff = d.changes(native.trace, direct)
    diff["score"] = o.error(native.score, scores_by_arm["direct"])
    return {k: f.sign(v) for k, v in scores_by_arm.items()}, native, diff


@torch.no_grad()
def commit(stack, data, history, params):
    old = tuple(tuple(v.clone() for v in cache) for cache in stack.prev)
    clean = d.route(stack, data)
    normal, read, diff = infer(stack, clean, prepare(data, history, clean), params)
    reverse, back, rdiff = infer(
        stack, clean, prepare(data, history.reverse(), clean), params
    )
    for name in ("majority", "posterior", "remove"):
        if not f.equal(normal[name], reverse[name]):
            raise ArithmeticError("order-invariant control")

    def replay_record(h):
        return replay(stack, clean, prepare(data, h, clean), params)

    corrected = replay_record(history.edit())
    withdrawn = replay_record(history.edit().edit())
    reapplied = replay_record(history.edit().edit().edit())
    restored(read, withdrawn)
    restored(corrected, reapplied)
    d.check_clean(stack, data, clean)
    f.check(stack.prev, old)
    diff.update({"reverse_" + k: v for k, v in rdiff.items()})
    checks = {
        "ordinary_preserved": len(data.x),
        "restored": len(data.x),
        "reapplied": len(data.x),
        "edited_bits": int((read.bit != corrected.bit).sum()),
        "edited_scores": int((read.score != corrected.score).sum()),
        "edited_matrix2": o.error(
            read.trace.middle.state, corrected.trace.middle.state
        ),
        "direct_error": diff,
        "write_effect": d.changes(read.trace, clean),
        "reverse_matrix2": o.error(read.trace.middle.state, back.trace.middle.state),
    }
    return normal, reverse, checks


def grade(world, history, normal, reverse):
    """Reveal a question and target only after both orderings are committed."""
    q, y = d.reveal(world)
    r, t = world.wiring.T
    masks = {
        "all": torch.ones_like(q, dtype=torch.bool),
        **consensus(history),
        "sensor0": q == 0,
        "sensor1": q == 1,
        "shared": r == t,
        "different": r != t,
    }

    def compare(reference, other, mask):
        ref = reference == y
        hit = other == y
        return {
            "hit": int((mask & hit).sum()),
            "fixed": int((mask & ref & ~hit).sum()),
            "lost": int((mask & ~ref & hit).sum()),
            "different": int((mask & (reference != other)).sum()),
        }

    result = {}
    for label, mask in masks.items():
        arms = {}
        for name in normal:
            arms[name] = compare(normal["native"], normal[name], mask)
            arms["reverse_" + name] = compare(reverse["native"], reverse[name], mask)
            arms["order_" + name] = compare(normal[name], reverse[name], mask)
        result[label] = {"rows": int(mask.sum()), "arms": arms}
    return result


def trial(env):
    stack = o.t.make(env["net"])
    basis = d.axes(env["axes"])

    def examples(split, n):
        world, history = draw(env, basis, split, n)
        with torch.no_grad():
            features = prepare(world.visible, history, d.route(stack, world.visible))
        return features, d.reveal(world)[1]

    params, meta = train(stack, env, examples("train", 512), examples("valid", 128))
    world, history = draw(env, basis, "test", 512)
    normal, reverse, audit = commit(stack, world.visible, history, params)
    return {
        "seeds": env,
        "training": meta,
        "audit": audit,
        "groups": grade(world, history, normal, reverse),
    }


def study(envs):
    rows = [trial(env) for env in envs]
    audit = d.audit(rows)
    effect = [r["audit"]["reverse_matrix2"] for r in rows]
    audit["reverse_matrix2"] = {
        "maximum": max(v["maximum"] for v in effect),
        "changed": sum(v["changed"] for v in effect),
    }
    return {
        "rows": rows,
        "groups": d.summary(rows),
        "audit": audit,
        "change_threshold": o.TOL,
        "trainable_counts": {
            "native": 62,
            "input": 55,
            "hidden": 55,
            "majority": 25,
            "posterior": 25,
        },
        "note": "Only queried sensor labels supervise learning and checkpoint selection. The known posterior integrates the fixed device switches and uniform tool polarity. Correction flips the first historical report and replays all observations. Reverse moves identifiers with observations. Plain and reverse_ entries compare each arm to native in that order. Order_ entries compare the same arm across orders with original as reference and reversed hits shown. Positive gaps, fixes and leave-one-environment-out minima favor the reference. Tie denotes the two device-1 readings disagreeing. Simultaneously flipping the latent score and the residual direction leaves the prediction invariant.",
    }


if __name__ == "__main__":
    o.t.setup()
    print(
        json.dumps(
            study(schedule(2801001)),
            sort_keys=True,
            allow_nan=False,
            separators=(",", ":"),
        )
    )
