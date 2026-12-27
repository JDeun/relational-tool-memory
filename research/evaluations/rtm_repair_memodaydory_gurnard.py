"""GURNARD. Write one learned coordinate in a single layer 1 to 3 path.

For each action v is the write direction. The learned report projector
is orthogonalized against v. This excludes a hidden copy of the erased
coordinate in the replacement itself. A separate audit retains the original
h1 for exact correction and tests the precision of a cheaper inverse.
"""

import json
import math
from typing import NamedTuple

import rtm_repair_memodaydory_haglet as h
import torch
from torch.nn import functional as F

c, b, d, f, o, D = h.c, h.b, h.d, h.f, h.o, h.D
AMPLITUDE = 9 / 8
LEARNED = ("native", "add", "input", "output")
schedule = h.schedule


def draw(seeds, basis, convention, n):
    obs, env = c.draw(seeds, basis[0], convention, n)
    x = AMPLITUDE * (obs.reports @ basis) + obs.noise
    return h.Signals(x, obs.cue, (x @ basis.T).abs()), env


def known_law(data, basis, convention):
    projection = data.x @ basis.T
    useful = data.cue ^ convention
    reliability = torch.where(
        torch.arange(2) == useful[:, None],
        data.x.new_tensor(7 / 8),
        data.x.new_tensor(1 / 2),
    )
    return projection, reliability * (AMPLITUDE * projection).tanh().abs()


def initialize(env):
    params = {k: v for k, v in h.initialize(env).items() if not k.startswith("cue")}
    for suffix in ("", "_gate", "_uv"):
        params["add" + suffix] = (
            params["native" + suffix].detach().clone().requires_grad_()
        )
    return params


class Axes(NamedTuple):
    read: torch.Tensor
    unit: torch.Tensor
    scale: torch.Tensor


def axes(weights):
    """Two action-specific bases. Precomputable once when fitting ends."""
    u, v = weights.unbind(1)
    scale = v.norm(dim=1)
    if not (scale > 0).all():
        raise ArithmeticError("degenerate write axis")
    unit = v / scale[:, None]
    return Axes(u - f.dot(u, unit)[:, None] * unit, unit, scale)


def overwrite(x, action, z, basis):
    unit = basis.unit[action]
    replacement = z * basis.scale[action] * f.dot(x, basis.read[action]).tanh()
    original = f.dot(x, unit)
    return x + (replacement - original)[:, None] * unit


def direct(x, action, z, weights):
    """Contract the same map against v/(v.v), without unit directions."""
    u, v = weights.unbind(1)
    dual = v / f.dot(v, v)[:, None]
    projector = u - f.dot(u, dual)[:, None] * v
    report = z * f.dot(x, projector[action]).tanh()
    return x + (report - f.dot(x, dual[action]))[:, None] * v[action]


def restore_scalar(edited, unit, original):
    """Exact over the reals. FP64 inverse quality must be measured."""
    return edited + (original - f.dot(edited, unit))[:, None] * unit


class Lower(NamedTuple):
    low: object
    h1: torch.Tensor


def lower(stack, x):
    net = stack.nets[0]
    step = o.project(net, f.prefix(stack, len(x))[0], x)
    return Lower(step.cache, o.emit(net, 0, x, step))


def path(stack, prefix, action, z, params, method="native"):
    if method == "native":
        x = overwrite(prefix.h1, action, z, axes(params["native_uv"]))
    elif method == "direct":
        x = direct(prefix.h1, action, z, params["native_uv"])
    elif method == "add":
        x = h.write(prefix.h1, action, z, params["add_uv"])
    else:
        raise ValueError("invalid writer")
    middle, h3 = b.upper(stack, x)
    trace = d.Trace(prefix.low, middle, x, h3)
    score = d.linear(h3, params["add" if method == "add" else "native"])
    return trace, score, f.sign(score)


def objectives(stack, items, params):
    data = items.signals
    n = len(data.cue)
    a = torch.arange(2).repeat(n)
    z = items.response.flatten()
    x = items.h1.repeat_interleave(2, 0)
    main = overwrite(x, a, z, axes(params["native_uv"]))
    add = h.write(x, a, z, params["add_uv"])
    first, other = b.upper(stack, torch.cat((main, add)))[1].chunk(2, 0)
    values = {
        "native": d.linear(first, params["native"]),
        "add": d.linear(other, params["add"]),
    }
    both = h.Signals(*(v.repeat_interleave(2, 0) for v in data))
    for name in h.READERS:
        values[name] = h.read(
            both, items.h3.repeat_interleave(2, 0), a, z, params[name], name
        )
    losses = {}
    for name, value in values.items():
        cost = F.softplus(-value.reshape(n, 2) * items.y[:, None])
        p = h.log_odds(data, params[name + "_gate"]).sigmoid()
        losses[name] = (p * cost[:, 0] + (1 - p) * cost[:, 1]).mean()
    return losses


@torch.no_grad()
def validate(stack, data, env, params):
    prefix = lower(stack, data.x)
    scores = {}
    for name in LEARNED:
        a = h.choose(data, params[name + "_gate"])
        z = h.Probe(env).ask(a)
        if name in h.READERS:
            feature = b.upper(stack, prefix.h1)[1] if name == "output" else None
            scores[name] = h.read(data, feature, a, z, params[name], name)
        else:
            scores[name] = path(stack, prefix, a, z, params, name)[1]
    y = env.reveal()[1]
    return {name: float(d.loss(value, y)) for name, value in scores.items()}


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
                    raise ArithmeticError("nonfinite validation loss")
                if name not in chosen or value < chosen[name]["loss"]:
                    chosen[name] = {"step": step, "loss": value}
                    for k, v in params.items():
                        if k == name or k.startswith(name + "_"):
                            selected[k] = v.detach().clone()
    return selected, {
        "chosen": chosen,
        "checkpoints": history,
        "gates": {k: selected[k + "_gate"].tolist() for k in LEARNED},
    }


def different_words(left, right):
    if left.dtype != D or right.dtype != D:
        raise ValueError("FP64 required")
    return int(
        (left.contiguous().view(torch.int64) != right.contiguous().view(torch.int64))
        .any(1)
        .sum()
    )


def revision(stack, prefix, action, z, params, before):
    """An existing calibration sign is corrected. No new device is queried."""
    trace, _, bits = before
    basis = axes(params["native_uv"])
    unit = basis.unit[action]
    lost = f.dot(prefix.h1, unit)
    back = restore_scalar(trace.h1, unit, lost)
    wanted = z * basis.scale[action] * f.dot(prefix.h1, basis.read[action]).tanh()
    restored_prefix = Lower(prefix.low, prefix.h1.clone())
    corrected = path(stack, restored_prefix, action, -z, params)
    d.restored(before, path(stack, restored_prefix, action, z, params))
    d.restored(corrected, path(stack, restored_prefix, action, -z, params))
    return {
        "restored": len(action),
        "reapplied": len(action),
        "changed_bits_on_edit": int((bits != corrected[2]).sum()),
        "scalar_recovery_nonidentical": different_words(back, prefix.h1),
        "scalar_recovery_error": o.error(back, prefix.h1),
        "replacement_error": o.error(f.dot(trace.h1, unit), wanted),
        "edit_matrix2": o.error(trace.middle.state, corrected[0].middle.state),
    }


def byte_cost(trace, action, z):
    def row_size(tensor):
        return tensor[0].numel() * tensor.element_size()

    original = row_size(trace.h1)
    mid = sum(row_size(v) for v in trace.middle)
    return {
        "exact_replay_h1": original,
        "replay_action_and_response_unpacked": row_size(action) + row_size(z),
        "replay_h1_plus_unpacked_action_response": original
        + row_size(action)
        + row_size(z),
        "alternative_lossy_h1_and_one_coordinate": original + trace.h1.element_size(),
        "one_upper_cache_matrix_and_tail": mid,
        "two_upper_caches_if_snapshotted": 2 * mid,
        "two_h1_if_snapshotted": 2 * original,
    }


@torch.no_grad()
def commit(stack, data, env, params, basis, convention):
    old = tuple(tuple(v.clone() for v in cache) for cache in stack.prev)
    prefix = lower(stack, data.x)
    actions = {k: h.choose(data, params[k + "_gate"]) for k in LEARNED}
    a = actions["native"]
    actions["inverse"] = 1 - a
    z = h.Probe(env).ask(a)
    before = path(stack, prefix, a, z, params)
    trace, score, bit = before
    # Ordinary h3 is not an input to the native decision.
    cache, h3 = b.upper(stack, prefix.h1)
    clean = d.Trace(prefix.low, cache, prefix.h1, h3)
    expanded, other, direct_bit = path(stack, prefix, a, z, params, "direct")
    projections, strength = known_law(data, basis, convention)
    actions["oracle"] = strength.argmax(1)
    bits = {
        "native": bit,
        "direct": direct_bit,
        "remove": f.sign(d.linear(h3, params["native"])),
        "oracle_shared": h.known_read(projections, a, z),
    }
    for k in h.READERS:
        bits[k + "_shared"] = f.sign(h.read(data, h3, a, z, params[k], k))
    for name in ("add", "inverse", "input", "output", "oracle"):
        choice = actions[name]
        response = h.Probe(env).ask(choice)
        if name in h.READERS:
            bits[name] = f.sign(h.read(data, h3, choice, response, params[name], name))
        elif name == "oracle":
            bits[name] = h.known_read(projections, choice, response)
        else:
            method = "native" if name == "inverse" else name
            variant, _, bits[name] = path(
                stack, prefix, choice, response, params, method
            )
            if name == "add":
                add_effect = d.changes(variant, clean)
    diff = d.changes(trace, expanded)
    diff["score"] = o.error(score, other)
    checks = revision(stack, prefix, a, z, params, before)
    d.check_clean(stack, d.Inputs(data.x, torch.zeros_like(z)), clean)
    f.check(stack.prev, old)
    checks.update(
        {
            "direct_error": diff,
            "ordinary_preserved": len(bit),
            "write_effect": d.changes(trace, clean),
            "add_effect": add_effect,
            "direct_disagreement": int((bit != direct_bit).sum()),
            "probes_per_arm": len(a),
            "bytes_per_row": byte_cost(trace, a, z),
        }
    )
    return bits, actions, strength, checks


def trial(seeds):
    stack = o.t.make(seeds["net"])
    basis = d.axes(seeds["axes"])
    convention = int(torch.randint(2, (), generator=f.rng(seeds["convention"])))
    training = h.training_examples(
        stack, *draw(seeds["train"], basis, convention, 1024)
    )
    validation = draw(seeds["valid"], basis, convention, 256)
    params, meta = train(stack, seeds, training, validation)
    data, env = draw(seeds["test"], basis, convention, 512)
    bits, actions, strength, checks = commit(
        stack, data, env, params, basis, convention
    )
    return {
        "seeds": seeds,
        "training": meta,
        "preferred_at_cue0": convention,
        "audit": checks,
        "groups": h.grade(data, env, bits, actions, strength),
    }


def aggregate(checks):
    def pool(values):
        return {
            "changed": sum(v["changed"] for v in values),
            "maximum": max(v["maximum"] for v in values),
        }

    result = {}
    for name, v in checks[0].items():
        entries = [r[name] for r in checks]
        if name == "bytes_per_row":
            if not all(r == v for r in entries):
                raise ArithmeticError("different layouts")
            result[name] = v
        elif isinstance(v, int):
            result[name] = sum(entries)
        elif "maximum" in v:
            result[name] = pool(entries)
        else:
            result[name] = {k: pool([e[k] for e in entries]) for k in v}
    return result


def study(envs):
    rows = [trial(env) for env in envs]
    groups = d.summary(rows)
    arms = groups["all"]["arms"]
    return {
        "rows": rows,
        "groups": groups,
        "audit": aggregate([r["audit"] for r in rows]),
        "change_threshold": o.TOL,
        "beats_all": all(
            min(v["gap"], v["loo"]) > 0 for k, v in arms.items() if k != "native"
        ),
        "logical_cost_per_row": {
            "writer_columns": [
                "length8_dots",
                "pointwise_scalar_multiplies",
                "scalar_subtractions",
                "tanh",
                "length8_scaled_adds",
            ],
            "writer": {
                "native": [2, 2, 1, 1, 1],
                "direct": [2, 1, 1, 1, 1],
                "add": [1, 1, 0, 1, 1],
                "remove": [0, 0, 0, 0, 0],
            },
            "upper_passes": {
                "native": 1,
                "direct": 1,
                "add": 1,
                "remove": 1,
                "inverse": 1,
                "input": 0,
                "output": 1,
                "oracle": 0,
            },
            "output_head_dot_width": {
                "native": 8,
                "direct": 8,
                "add": 8,
                "remove": 8,
                "input": 12,
                "output": 12,
            },
            "correction_undo_reapply_extra_upper_passes": 3,
            "lost_projections": 1,
            "delayed_answer_bits": 1,
            "replay_action_and_response_logical_bits": 2,
        },
        "note": "Only training expands two alternatives. Each test path uses one probe before the question. Native replaces one coordinate with a signed nonlinear projection of its orthogonal complement. Direct contracts the same write with a dual vector. Add is the original separately trained additive writer. Shared uses native choices and responses. Oracle knows the signed axes and law. Known expected hits are not measurements. Positive gaps favor native. The costs assume fixed bases precomputed per action after fitting and exclude common selection, shared prefix, frozen weights, temporary and audit allocations. Recovery of h1 from edited h1 and a scalar is exact only in real arithmetic. Exact replay retains original h1, action and response with the unchanged prefix and coefficients. Snapshot sizes are alternatives, not additive. No runtime or RSS estimates.",
    }


if __name__ == "__main__":
    o.t.setup()
    print(
        json.dumps(
            study(schedule(3001001)),
            sort_keys=True,
            allow_nan=False,
            separators=(",", ":"),
        )
    )
