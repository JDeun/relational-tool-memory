"""FLYINGFOX. A device-specific count memory at the recurrent operator."""

import json
import math
from typing import NamedTuple

import rtm_repair_memodaydory_sawtooth as m
import torch
from torch.nn import functional as F

b, d, f, o, D = m.b, m.d, m.f, m.o, m.D
RESIDUAL = (*m.RESIDUAL, "sequence")


def draw(env, basis, split, n):
    world = b.draw(env[split], basis, n)
    g = f.rng(env["history"][split])
    latent = (1 - 2 * torch.randint(2, (n,), generator=g)).to(D)
    flips = torch.randint(16, (n, 2), generator=g) < torch.tensor([5, 1])
    switches = 1 - 2 * flips.to(D)
    devices = torch.tensor([0, 0, 0, 1, 1]).expand(n, -1)
    noise = 1 - 2 * (torch.randint(8, (n, 5), generator=g) == 0).to(D)
    reports = latent[:, None] * switches.gather(1, devices) * noise
    visible = d.Inputs(world.visible.x, world.visible.report * latent)
    return world._replace(visible=visible), m.History(devices, reports)


def add(state, device, value, epsilon=False):
    """Use a dedicated one-head state. Exact basis keys enter after normalization."""
    if ((device < 0) | (device > 1)).any():
        raise ValueError("unknown device")
    key = F.one_hot(device, 3).to(D)
    if epsilon:
        key = o.g.s.unit(key)
    row = state[torch.arange(len(state)), 0, device]
    desired = row + torch.stack((value, torch.zeros_like(value)), 1)
    return o.g.s.advance(
        state,
        state.new_zeros(len(state), 1),
        state.new_ones(len(state), 1),
        key[:, None, None],
        desired[:, None, None],
    )


def scan(history, epsilon=False):
    state = history.value.new_zeros(len(history.value), 1, 3, 2)
    for device, value in zip(history.device.T, history.value.T, strict=True):
        state = add(state, device, value, epsilon)
    return state


def replace(state, device, old, new):
    """No original history is needed apart from the one record being edited."""
    return add(add(state, device, -old), device, new)


def counters(state):
    return state[:, 0, :2, 0]


def direct(history):
    plus, minus = m.counts(history)
    return (plus - minus).to(D)


def posterior(history):
    """Sum over the fixed signs of both devices with flip rates 5/16 and 1/16."""
    plus, minus = m.counts(history)
    pos, neg = torch.tensor([11, 15]), torch.tensor([5, 1])
    a, c = 7**plus, 7**minus
    p = (pos * a + neg * c).prod(1)
    q = (pos * c + neg * a).prod(1)
    return (p - q).to(D) / (p + q).to(D)


def trust(values, coeff):
    a, scale = coeff
    return torch.tanh((a * torch.tanh(scale * values)).sum(1))


class Features(NamedTuple):
    x: torch.Tensor
    report: torch.Tensor
    h1: torch.Tensor
    h3: torch.Tensor
    state: torch.Tensor
    tokens: torch.Tensor
    majority: torch.Tensor
    posterior: torch.Tensor

    def batch(self, index):
        return Features(*(v[index] for v in self))


def prepare(data, history, clean):
    state = scan(history)
    if not f.equal(counters(state), direct(history)):
        raise ArithmeticError("counter mismatch")
    if state[:, :, 2].count_nonzero() or state[:, :, :, 1].count_nonzero():
        raise ArithmeticError("unrelated relation cells")
    value = history.value[..., None]
    tokens = torch.cat(
        (F.one_hot(history.device, 2).to(D), value, torch.ones_like(value)), 2
    )
    return Features(
        data.x,
        data.report,
        clean.h1,
        clean.h3,
        state,
        tokens,
        history.value.sum(1).sign(),
        posterior(history),
    )


def initialize(env):
    params = m.initialize(env)
    for key in ("native", "native_uv", "native_encoder"):
        params[key.replace("native", "sequence")] = (
            params[key].detach().clone().requires_grad_()
        )
    for arm in m.LEARNED:
        params[arm + "_encoder"] = torch.full((2, 2), 0.5, dtype=D, requires_grad=True)
    return params


def scores(stack, features, params):
    values = counters(features.state)
    weights = {arm: trust(values, params[arm + "_encoder"]) for arm in m.LEARNED}
    weights.update(
        majority=features.majority,
        posterior=features.posterior,
        sequence=m.encode(features.tokens, params["sequence_encoder"])[1],
    )
    s = {k: features.report * v for k, v in weights.items()}
    out = {
        "input": m.mixture(features.x, params["input"], s["input"]),
        "hidden": m.mixture(features.h3, params["hidden"], s["hidden"]),
    }
    changed = torch.cat(
        [b.residual(features.h1, s[k], params[k + "_uv"]) for k in RESIDUAL]
    )
    outputs = b.upper(stack, changed)[1].chunk(len(RESIDUAL), 0)
    for arm, h3 in zip(RESIDUAL, outputs, strict=True):
        out[arm] = d.linear(h3, params[arm])
    return out


def train(stack, env, training, validation):
    features, y = training
    check, target = validation
    if not len(y) or len(y) % d.BATCH:
        raise ValueError("whole cyclic batches required")
    if any(v.requires_grad for net in stack.nets for v in net.w.values()):
        raise ValueError("frozen backbone required")
    params = initialize(env)
    adam = torch.optim.Adam(list(params.values()), lr=0.03)
    chosen, selected, losses = {}, {}, []
    for step in range(1, max(d.CHECKPOINTS) + 1):
        start = (step - 1) * d.BATCH % len(y)
        ix = slice(start, start + d.BATCH)
        adam.zero_grad(set_to_none=True)
        logits = scores(stack, features.batch(ix), params)
        sum(d.loss(value, y[ix]) for value in logits.values()).backward()
        adam.step()
        if step in d.CHECKPOINTS:
            with torch.no_grad():
                values = scores(stack, check, params)
                row = {
                    name: float(d.loss(value, target)) for name, value in values.items()
                }
                for name, value in row.items():
                    if not math.isfinite(value):
                        raise ArithmeticError("nonfinite loss")
                    if name not in chosen or value < chosen[name]["loss"]:
                        chosen[name] = {"step": step, "loss": value}
                        for k, v in params.items():
                            if k == name or k.startswith(name + "_"):
                                selected[k] = v.detach().clone()
                losses.append({"step": step, "loss": row})
    return selected, {"chosen": chosen, "checkpoints": losses}


def replay(stack, clean, report, state, params):
    s = report * trust(counters(state), params["native_encoder"])
    trace = b.route(stack, clean, s, params["native_uv"])
    score = d.linear(trace.h3, params["native"])
    return m.Read(state, s, trace, score, f.sign(score))


def infer(stack, data, history, clean, params):
    features = prepare(data, history, clean)
    native = replay(stack, clean, data.report, features.state, params)
    logits = scores(stack, features, params)
    if not f.equal(f.sign(logits["native"]), native.bit):
        raise ArithmeticError("batched and individual read mismatch")
    logits["native"] = native.score
    uv, head = params["native_uv"], params["native"]
    # Recompute the two counts from uncompressed observations with no state read.
    s = data.report * trust(direct(history), params["native_encoder"])
    h = m.transform(clean.h1, s, uv)
    cache, h3 = b.upper(stack, h)
    expanded = d.Trace(clean.low, cache, h, h3)
    logits["direct"] = d.linear(h3, head)
    logits["remove"] = d.linear(clean.h3, head)
    logits["inverse"] = d.linear(b.route(stack, clean, -native.s, uv).h3, head)
    diff = d.changes(native.trace, expanded)
    diff["score"] = o.error(native.score, logits["direct"])
    diff["coefficient"] = o.error(native.s, s)
    return {k: f.sign(v) for k, v in logits.items()}, native, diff


@torch.no_grad()
def commit(stack, data, history, params):
    original = tuple(tuple(v.clone() for v in cache) for cache in stack.prev)
    clean = d.route(stack, data)
    normal, read, diff = infer(stack, data, history, clean, params)
    reverse, back, rdiff = infer(stack, data, history.reverse(), clean, params)

    def replay_state(state):
        return replay(stack, clean, data.report, state, params)

    corrected = replay_state(scan(history.edit()))
    withdrawn = replay_state(scan(history.edit().edit()))
    reapplied = replay_state(scan(history.edit().edit().edit()))
    m.restored(read, withdrawn)
    m.restored(corrected, reapplied)
    device, old = history.device[:, 0], history.value[:, 0]
    edited = replace(read.hidden, device, old, -old)
    undo = replace(edited, device, -old, old)
    redo = replace(undo, device, old, -old)
    for state, expected in ((edited, corrected), (undo, read), (redo, corrected)):
        m.restored(expected, replay_state(state))
    # A diagnostic only: applying the model's epsilon-based unit projection to
    # an already exact basis vector breaks the integer-addition identity.
    approximate = scan(history, epsilon=True)
    approximation = replay_state(approximate)
    reverse_approx = scan(history.reverse(), epsilon=True)
    reverse_read = replay_state(reverse_approx)
    d.check_clean(stack, data, clean)
    f.check(stack.prev, original)
    diff.update({"reverse_" + k: v for k, v in rdiff.items()})
    checks = {
        "ordinary_preserved": len(data.x),
        "restored": len(data.x),
        "reapplied": len(data.x),
        "incremental_restored": len(data.x),
        "edited_bits": int((read.bit != corrected.bit).sum()),
        "edited_scores": int((read.score != corrected.score).sum()),
        "edited_matrix2": o.error(
            read.trace.middle.state, corrected.trace.middle.state
        ),
        "direct_error": diff,
        "write_effect": d.changes(read.trace, clean),
        "reverse_matrix2": o.error(read.trace.middle.state, back.trace.middle.state),
        "reverse_state_changes": int(
            (read.hidden != back.hidden).flatten(1).any(1).sum()
        ),
        "reverse_score_changes": int((read.score != back.score).sum()),
        "epsilon_state": o.error(read.hidden, approximate),
        "epsilon_bits": int((read.bit != approximation.bit).sum()),
        "epsilon_order_state": o.error(approximate, reverse_approx),
        "epsilon_order_bits": int((approximation.bit != reverse_read.bit).sum()),
    }
    return normal, reverse, checks


def trial(env):
    stack = o.t.make(env["net"])
    basis = d.axes(env["axes"])

    def examples(split, n):
        world, history = draw(env, basis, split, n)
        with torch.no_grad():
            features = prepare(world.visible, history, d.route(stack, world.visible))
        return features, d.reveal(world)[1]

    params, training = train(stack, env, examples("train", 512), examples("valid", 128))
    world, history = draw(env, basis, "test", 512)
    normal, reverse, audit = commit(stack, world.visible, history, params)
    return {
        "seeds": env,
        "training": training,
        "audit": audit,
        "groups": m.grade(world, history, normal, reverse),
        "coefficients": {k: params[k + "_encoder"].tolist() for k in m.LEARNED},
    }


def study(envs):
    rows = [trial(env) for env in envs]
    audit = d.audit(rows)
    for name in ("reverse_matrix2", "epsilon_state", "epsilon_order_state"):
        values = [r["audit"][name] for r in rows]
        audit[name] = {
            "maximum": max(v["maximum"] for v in values),
            "changed": sum(v["changed"] for v in values),
        }
    for name in (
        "incremental_restored",
        "reverse_state_changes",
        "reverse_score_changes",
        "epsilon_bits",
        "epsilon_order_bits",
    ):
        audit[name] = sum(r["audit"][name] for r in rows)
    groups = d.summary(rows)
    arms = groups["all"]["arms"]

    def better(name):
        return all(
            min(arms[prefix + name][k] for k in ("gap", "loo")) > 0
            for prefix in ("", "reverse_")
        )

    return {
        "rows": rows,
        "groups": groups,
        "audit": audit,
        "change_threshold": o.TOL,
        "trainable_counts": {
            "native": 29,
            "sequence": 62,
            "input": 22,
            "hidden": 22,
            "majority": 25,
            "posterior": 25,
        },
        "order_invariant": arms["order_native"]["different"] == 0
        and audit["reverse_state_changes"] == audit["reverse_score_changes"] == 0,
        "beats_sequence": better("sequence"),
        "beats_direct": better("direct"),
        "epsilon_basis_norm": float(o.g.s.unit(torch.eye(3, dtype=D))[0].norm()),
        "note": "The separate 3x2 head uses two cells, exact one-hot keys at the recurrent operator, unit strength, and zero log decay. Epsilon diagnostics apply the model's unit function once more. First-event correction subtracts the old value then inserts the replacement. Checkpoints are independently selected with no coefficient constraints. Sequence is a newly trained four-unit recurrent encoder. Reverse moves tags with values. Plain and reverse_ arms compare to native in the corresponding order. Order_ entries compare each arm to its own original order, showing reversed hits. Positive gaps, fixes and leave-one-environment-out minima favor the reference. Tie denotes disagreement on device 1. Both orders must strictly win even after omitting one environment for a comparison to pass.",
    }


if __name__ == "__main__":
    o.t.setup()
    print(
        json.dumps(
            study(m.schedule(2802001)),
            sort_keys=True,
            allow_nan=False,
            separators=(",", ":"),
        )
    )
