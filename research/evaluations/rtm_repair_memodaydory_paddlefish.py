"""PADDLEFISH. Retain measurement type and device while forgetting arrival order."""

import json
import math
from itertools import product
from typing import NamedTuple

import rtm_repair_memodaydory_flyingfox as x
import torch
from torch.nn import functional as F

m, b, d, f, o, D = x.m, x.b, x.d, x.f, x.o, x.D
RATES = {"1/4": 1, "0": 0, "1/2": 2, "3/4": 3}
COMMANDS = (0, 0, 1, 2, 3, 5)
RESIDUAL = ("native", "merged", "recent", "posterior")
TRAINED = (*RESIDUAL, "input")
ENCODER_SIZE = (6 + 1) * 8 + (8 + 1)


def schedule(base, count=8):
    rows = []
    used = []
    for start in range(base, base + 100 * count, 100):
        row = m.schedule(start, 1)[0]
        for rate, offset in zip(("0", "1/2", "3/4"), (50, 60, 70), strict=True):
            keys = (*row["test"], "history")
            row[rate] = dict(
                zip(keys, range(start + offset, start + offset + 7), strict=True)
            )
        for item in row.values():
            used.extend(item.values() if isinstance(item, dict) else (item,))
        rows.append(row)
    if len(set(used)) != len(used) or not all(base <= k < base + 1000 for k in used):
        raise ValueError("seed collision")
    return rows


class Sample(NamedTuple):
    world: d.World
    history: m.History
    changed: torch.Tensor
    flipped: torch.Tensor


def draw(env, basis, split, n):
    if split in ("train", "valid", "1/4"):
        name = "test" if split == "1/4" else split
        seeds = env[name]
        seed = env["history"][name]
        rate = 1
    else:
        seeds = env[split]
        seed = seeds["history"]
        rate = RATES[split]
    world = b.draw(seeds, basis, n)
    g = f.rng(seed)
    old = (1 - 2 * torch.randint(2, (n,), generator=g)).to(D)
    changed = torch.randint(4, (n,), generator=g) < rate
    now = old * (1 - 2 * changed.to(D))
    flipped = torch.randint(16, (n, 2), generator=g) < torch.tensor([5, 1])
    devices = 1 - 2 * flipped.to(D)
    signals = torch.stack((old, now, torch.ones_like(now)), 1)
    tags = torch.tensor(COMMANDS).expand(n, -1)
    expected = signals.gather(1, tags // 2) * devices.gather(1, tags % 2)
    noisy = expected * (1 - 2 * (torch.randint(8, (n, 6), generator=g) == 0).to(D))
    data = d.Inputs(world.visible.x, world.visible.report * now)
    # The device attribute is a complete tagged command, not just its low bit.
    return Sample(
        world._replace(visible=data), m.History(tags, noisy), changed, flipped
    )


def add(state, tag, value):
    """Exact basis key and one selected component of the two-value row."""
    row = tag // 2
    key = F.one_hot(row, 3).to(D)
    previous = state[torch.arange(len(tag)), 0, row]
    updated = previous + F.one_hot(tag % 2, 2).to(D) * value[:, None]
    return o.g.s.advance(
        state,
        state.new_zeros(len(tag), 1),
        state.new_ones(len(tag), 1),
        key[:, None, None],
        updated[:, None, None],
    )


def scan(history):
    state = history.value.new_zeros(len(history.value), 1, 3, 2)
    for cmd, value in zip(history.device.T, history.value.T, strict=True):
        state = add(state, cmd, value)
    return state


def direct(history):
    return (F.one_hot(history.device, 6) * history.value[:, :, None]).sum(1)


def posterior(history):
    """Fixed training law, including on shifted tests. Sum the 16 latent states."""
    signals = []
    odds = []
    current = []
    for old, flip, a, b1 in product((-1, 1), repeat=4):
        now = old * flip
        signals.append((old * a, old * b1, now * a, now * b1, a, b1))
        odds.append(
            (3 if flip > 0 else 1) * (11 if a > 0 else 5) * (15 if b1 > 0 else 1)
        )
        current.append(now)
    expected = torch.tensor(signals)[:, history.device]
    weights = torch.tensor(odds)[:, None] * (7 ** (expected == history.value).sum(-1))
    return (weights * torch.tensor(current)[:, None]).sum(0).to(D) / weights.sum(0).to(
        D
    )


def compress(values, arm):
    h, n, r = values.split(2, dim=1)
    if arm == "merged":
        return torch.cat((h + n, torch.zeros_like(n), r), 1)
    if arm == "recent":
        return torch.cat((torch.zeros_like(h), n, r), 1)
    return values


def encode(values, params):
    hidden = torch.tanh(values @ params[:48].reshape(6, 8) + params[48:56])
    return torch.tanh(hidden @ params[56:64] + params[64])


class Features(NamedTuple):
    x: torch.Tensor
    report: torch.Tensor
    h1: torch.Tensor
    state: torch.Tensor
    posterior: torch.Tensor

    def batch(self, index):
        return Features(*(v[index] for v in self))


def prepare(data, history, clean):
    state = scan(history)
    if not f.equal(state.flatten(1), direct(history)):
        raise ArithmeticError("counter mismatch")
    return Features(data.x, data.report, clean.h1, state, posterior(history))


def initialize(env):
    init = b.initialize(env)
    # The registered draw has 73 entries. A 6->8->1 affine/tanh pair with
    # biases consumes 56+9 entries. Reserve the unused tail without training it.
    encoder = 0.1 * f.rand(f.rng(env["encoder"]), 73)[:ENCODER_SIZE]
    params = {}
    for name in TRAINED:
        params[name] = init["native" if name in RESIDUAL else "input"]
        if name != "posterior":
            params[name + "_encoder"] = encoder
        if name in RESIDUAL:
            params[name + "_uv"] = init["uv"]
    return {k: v.detach().clone().requires_grad_() for k, v in params.items()}


def scores(stack, features, params):
    values = features.state.flatten(1)
    coeff = {
        name: features.report
        * encode(compress(values, name), params[name + "_encoder"])
        for name in TRAINED
        if name != "posterior"
    }
    coeff["posterior"] = features.report * features.posterior
    result = {"input": m.mixture(features.x, params["input"], coeff["input"])}
    combined = torch.cat(
        [b.residual(features.h1, coeff[k], params[k + "_uv"]) for k in RESIDUAL]
    )
    outputs = b.upper(stack, combined)[1].chunk(len(RESIDUAL), 0)
    for name, h in zip(RESIDUAL, outputs, strict=True):
        result[name] = d.linear(h, params[name])
    return result


def train(stack, env, training, validation):
    data, y = training
    check, target = validation
    if not len(y) or len(y) % d.BATCH:
        raise ValueError("whole batches required")
    if any(v.requires_grad for net in stack.nets for v in net.w.values()):
        raise ValueError("frozen backbone required")
    params = initialize(env)
    adam = torch.optim.Adam(list(params.values()), lr=0.03)
    chosen, selected, losses = {}, {}, []
    for step in range(1, max(d.CHECKPOINTS) + 1):
        offset = (step - 1) * d.BATCH % len(y)
        ix = slice(offset, offset + d.BATCH)
        adam.zero_grad(set_to_none=True)
        logits = scores(stack, data.batch(ix), params)
        sum(d.loss(v, y[ix]) for v in logits.values()).backward()
        adam.step()
        if step in d.CHECKPOINTS:
            with torch.no_grad():
                logits = scores(stack, check, params)
                row = {k: float(d.loss(v, target)) for k, v in logits.items()}
                for name, value in row.items():
                    if not math.isfinite(value):
                        raise ArithmeticError("nonfinite validation loss")
                    if name not in chosen or value < chosen[name]["loss"]:
                        chosen[name] = {"step": step, "loss": value}
                        for k, v in params.items():
                            if k == name or k.startswith(name + "_"):
                                selected[k] = v.detach().clone()
                losses.append({"step": step, "loss": row})
    return selected, {"chosen": chosen, "checkpoints": losses}


def replay(stack, clean, report, state, params):
    s = report * encode(state.flatten(1), params["native_encoder"])
    trace = b.route(stack, clean, s, params["native_uv"])
    score = d.linear(trace.h3, params["native"])
    return m.Read(state, s, trace, score, f.sign(score))


def infer(stack, data, history, clean, params):
    features = prepare(data, history, clean)
    native = replay(stack, clean, data.report, features.state, params)
    logits = scores(stack, features, params)
    if not f.equal(f.sign(logits["native"]), native.bit):
        raise ArithmeticError("batched read disagrees")
    logits["native"] = native.score
    uv, head = params["native_uv"], params["native"]
    s = data.report * encode(direct(history), params["native_encoder"])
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
    old = tuple(tuple(v.clone() for v in cache) for cache in stack.prev)
    clean = d.route(stack, data)
    bits, read, diff = infer(stack, data, history, clean, params)
    reverse, back, rdiff = infer(stack, data, history.reverse(), clean, params)

    def rerun(state):
        return replay(stack, clean, data.report, state, params)

    corrected = rerun(scan(history.edit()))
    withdrawn = rerun(scan(history.edit().edit()))
    reapplied = rerun(scan(history.edit().edit().edit()))
    m.restored(read, withdrawn)
    m.restored(corrected, reapplied)
    tag, sign = history.device[:, 0], history.value[:, 0]
    local = read.hidden
    for expected in (corrected, read, corrected):
        local = add(add(local, tag, -sign), tag, -sign)
        m.restored(expected, rerun(local))
        sign = -sign
    d.check_clean(stack, data, clean)
    f.check(stack.prev, old)
    diff.update({"reverse_" + k: v for k, v in rdiff.items()})
    return (
        bits,
        reverse,
        {
            "ordinary_preserved": len(bits["native"]),
            "restored": len(read.bit),
            "reapplied": len(read.bit),
            "incremental_restored": len(read.bit),
            "edited_bits": int((read.bit != corrected.bit).sum()),
            "edited_scores": int((read.score != corrected.score).sum()),
            "edited_matrix2": o.error(
                read.trace.middle.state, corrected.trace.middle.state
            ),
            "direct_error": diff,
            "write_effect": d.changes(read.trace, clean),
            "reverse_matrix2": o.error(
                read.trace.middle.state, back.trace.middle.state
            ),
            "reverse_state_changes": int(
                (read.hidden != back.hidden).flatten(1).any(1).sum()
            ),
            "reverse_score_changes": int((read.score != back.score).sum()),
            "reverse_predictions": {
                k: int((bits[k] != reverse[k]).sum()) for k in bits
            },
        },
    )


def grade(sample, bits):
    _, truth = d.reveal(sample.world)
    change = sample.changed
    d0 = sample.flipped[:, 0]
    masks = {
        "all": torch.ones_like(change),
        "changed_d0": change & d0,
        "changed_only": change & ~d0,
        "unchanged": ~change,
        "unchanged_d0": ~change & d0,
        "unchanged_clean": ~change & ~d0,
        "none_flipped": ~change & ~sample.flipped.any(1),
    }
    ref = bits["native"] == truth
    result = {}
    for group, mask in masks.items():
        arms = {}
        for k, v in bits.items():
            ok = v == truth
            arms[k] = {
                "hit": int((mask & ok).sum()),
                "fixed": int((mask & ref & ~ok).sum()),
                "lost": int((mask & ~ref & ok).sum()),
                "different": int((mask & (v != bits["native"])).sum()),
            }
        result[group] = {"rows": int(mask.sum()), "arms": arms}
    return result


def trial(env):
    stack = o.t.make(env["net"])
    basis = d.axes(env["axes"])

    def examples(split, n):
        sample = draw(env, basis, split, n)
        data = sample.world.visible
        with torch.no_grad():
            features = prepare(data, sample.history, d.route(stack, data))
        return features, d.reveal(sample.world)[1]

    params, meta = train(stack, env, examples("train", 1024), examples("valid", 256))
    snapshot = {k: v.clone() for k, v in params.items()}
    tests = {}
    for rate in RATES:
        sample = draw(env, basis, rate, 512)
        bits, reverse, checks = commit(
            stack, sample.world.visible, sample.history, params
        )
        groups = grade(sample, bits)
        reverse_hit = grade(sample, reverse)["all"]["arms"]
        checks["reverse_hit"] = {k: v["hit"] for k, v in reverse_hit.items()}
        tests[rate] = {"groups": groups, "audit": checks}
        if not all(f.equal(value, params[k]) for k, value in snapshot.items()):
            raise ArithmeticError("test adaptation")
    return {"seeds": env, "training": meta, "tests": tests}


def summarize(rows):
    audit = d.audit(rows)
    audit["reverse_hit"] = {
        k: sum(r["audit"]["reverse_hit"][k] for r in rows)
        for k in rows[0]["audit"]["reverse_hit"]
    }
    for key in (
        "reverse_state_changes",
        "reverse_score_changes",
        "incremental_restored",
    ):
        audit[key] = sum(v["audit"][key] for v in rows)
    audit["reverse_predictions"] = {
        k: sum(r["audit"]["reverse_predictions"][k] for r in rows)
        for k in rows[0]["audit"]["reverse_predictions"]
    }
    audit["reverse_matrix2"] = {
        "maximum": max(r["audit"]["reverse_matrix2"]["maximum"] for r in rows),
        "changed": sum(r["audit"]["reverse_matrix2"]["changed"] for r in rows),
    }
    groups = d.summary(rows)
    arms = groups["all"]["arms"]
    return {
        "groups": groups,
        "audit": audit,
        "order_invariant": not (
            audit["reverse_state_changes"]
            or audit["reverse_score_changes"]
            or any(audit["reverse_predictions"].values())
        ),
        "beats_time_ablations": all(
            min(arms[k]["gap"], arms[k]["loo"]) > 0 for k in ("merged", "recent")
        ),
        "beats_direct": min(arms["direct"]["gap"], arms["direct"]["loo"]) > 0,
    }


def study(envs):
    rows = [trial(env) for env in envs]
    tests = {rate: summarize([r["tests"][rate] for r in rows]) for rate in RATES}
    return {
        "rows": rows,
        "tests": tests,
        "change_threshold": o.TOL,
        "initializer_draws": 73,
        "encoder_size": ENCODER_SIZE,
        "same_rate_passed": tests["1/4"]["beats_time_ablations"],
        "shifted_passed": all(
            tests[k]["beats_time_ablations"] for k in RATES if k != "1/4"
        ),
        "direct_passed": all(t["beats_direct"] for t in tests.values()),
        "note": "H, N and R are matrix rows. Device 0 and 1 are columns. Reverse moves both tags with values. The frozen posterior uses transition probability 1/4 on every test. Merged adds H to N in the H row and clears N. Recent clears H. Unchanged means no tool transition. D0 indicates device 0 inverted. None_flipped also excludes device 1 inversion. Positive gaps, fixes and leave-one-out minima favor native. Test conditions share fitted weights. The specified affine-tanh 6 to 8 to 1 network needs 48+8+8+1=65 coefficients. Draw 73 as registered and reserve the final eight without training them.",
    }


if __name__ == "__main__":
    o.t.setup()
    print(
        json.dumps(
            study(schedule(2805001)),
            sort_keys=True,
            allow_nan=False,
            separators=(",", ":"),
        )
    )
