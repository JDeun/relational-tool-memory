"""ORCA. Choose two paid tests from a committed early matrix change.

A test receives one action vector and exposes only the selected observation.
The paired policies share exogenous uniforms, never each other's responses.
The second neural decision receives h3 only, with no report side input.
"""

import json
import math
from collections import Counter
from typing import NamedTuple

import rtm_repair_memodaydory_bream as b
import torch
from torch.nn import functional as F

g, t, DT = b.g, b.t, b.DT
MASTERS = tuple(2001001 + 100 * j for j in range(4))
CHECKPOINTS = (32, 64, 96)
BATCH = 128
TOL = 1e-8


def audit_seeds(masters):
    roles = ("network", "train", "selection", "test", "parameters")
    plan = [{k: s + i for i, k in enumerate(roles)} for s in masters]
    flat = [seed for row in plan for seed in row.values()]
    if len(flat) != len(set(flat)) or not all(2001001 <= i <= 2001999 for i in flat):
        raise ValueError("seed collision or out of range")
    return plan


class Inputs(NamedTuple):
    prefix: torch.Tensor
    reports: torch.Tensor


class Labels(NamedTuple):
    first: torch.Tensor
    second: torch.Tensor
    answer: torch.Tensor


class Observation(NamedTuple):
    a: torch.Tensor
    z: torch.Tensor
    b: torch.Tensor
    y: torch.Tensor


class Device:
    """One independent uniform per stage, consumed only by that stage."""

    def __init__(self, labels, z, noise):
        self.labels = labels
        self.z = z
        self.noise = noise

    @staticmethod
    def emit(action, correct, truth, noise):
        if action.shape != truth.shape or not bool((action.abs() == 1).all()):
            raise ValueError("select exactly one of two tests per row")
        return truth * torch.where(noise < torch.where(action == correct, 15, 8), 1, -1)

    def first(self, action):
        return self.emit(action, self.labels.first, self.z, self.noise[:, 0])

    def second(self, action):
        return self.emit(
            action, self.labels.second, self.labels.answer, self.noise[:, 1]
        )


class Trial(NamedTuple):
    x: Inputs
    labels: Labels
    device: Device
    logged: torch.Tensor | None


def draw(seed, n, lo, orientation, training=False):
    rng = torch.Generator().manual_seed(seed)

    def rand(k, *shape):
        return torch.randint(k, (n, *shape), generator=rng)

    def sign():
        return 2 * rand(2) - 1

    a, beta, z, y = (sign() for _ in range(4))
    reports = torch.stack([a, beta], 1) * torch.tensor(orientation)
    reports *= torch.where(rand(16, 2) < torch.tensor([14, 15]), 1, -1)
    public = Inputs(lo + rand(4), reports.to(DT))
    labels = Labels(a, beta * z, y)
    return Trial(
        public, labels, Device(labels, z, rand(16, 2)), sign() if training else None
    )


def token(a, z):
    return 12 + 2 * (a > 0).long() + (z > 0).long()


def setup(stack, x):
    lo, mid, hi = b.prefix(stack, x)
    v = stack.ctx.net.w["model.embed_tokens.weight"][4].expand(len(x.prefix), -1)
    lo, h1 = b.native(stack.nets[0], 0, lo, v)
    mid, h3 = b.native(stack.nets[1], 2, mid, h1)
    hi, _ = b.native(stack.nets[2], 4, hi, h3)
    return lo, mid, hi


class Model(NamedTuple):
    write: torch.Tensor
    left: torch.Tensor
    right: torch.Tensor


def initialize(seed):
    rng = torch.Generator().manual_seed(seed)

    def rand(*shape):
        return torch.randn(*shape, dtype=DT, generator=rng)

    return Model(0.025 * rand(2, 24), 0.3 * rand(2, 9, 24), 0.1 * rand(2, 25))


def classify(fit, h3, stage):
    v = torch.tanh(b.augmented(h3) @ fit.left[stage])
    return b.augmented(v) @ fit.right[stage]


def write(fit, reports):
    return (reports @ fit.write).reshape(-1, 4, 3, 2)


class Terms(NamedTuple):
    cache: object
    q: torch.Tensor
    gate: torch.Tensor
    decay: torch.Tensor
    beta: torch.Tensor
    key: torch.Tensor


def project(net, prev, x):
    u, packed, d, beta = g.cache._project(net, x)
    window = torch.cat((prev.tail, packed[:, None]), 1)
    v, k, q = g.cache._parts(net, window.transpose(1, 2))
    state = g.s.advance(prev.state, d, beta, k, v)
    cache = g.cache.Cache(window[:, 1:].clone(), state)
    q = g.s.unit(q).repeat_interleave(state.size(1) // q.size(1), 1)
    gate = F.silu(net.linear(g.cache._MIX + "z_proj", u))
    return Terms(cache, q, gate, d, beta.reshape(*k.shape[:-1]), k)


def transport(step, delta):
    """Homogeneous part of the lower recurrence. No additive innovation."""
    d = step.decay.exp()[..., None, None] * delta
    for k, w in zip(step.key.unbind(1), step.beta.unbind(1), strict=True):
        correction = w[..., None] * (d * k[..., None]).sum(-2)
        d = d - k[..., None] * correction.unsqueeze(-2)
    return d


def reverse(step, q):
    """Training-only transpose application for a trainable initial write."""
    for i in reversed(range(step.key.size(1))):
        k = step.key[:, i]
        q = q - k * ((k * q).sum(-1) * step.beta[:, i])[..., None]
    return q * step.decay.exp()[..., None]


def emit(net, layer, x, step, extra=None):
    read = b.raw(step, step.cache)
    if extra is not None:
        read = read + extra
    return g.post(net, layer, x, step.gate, read, Counter())


class State(NamedTuple):
    caches: tuple
    residual: torch.Tensor | None


class Record(NamedTuple):
    next: State
    h1: torch.Tensor
    h3: torch.Tensor
    h4: torch.Tensor
    key: torch.Tensor
    gate: torch.Tensor
    beta: torch.Tensor
    logit: torch.Tensor


def begin(prefix, fit, reports, mode):
    if mode == "off":
        return State(prefix, None)
    if mode not in ("literal", "direct", "drop_b", "negate_b"):
        raise ValueError("unknown carrier")
    if mode in ("drop_b", "negate_b"):
        reports = reports.clone()
        reports[:, 1] *= 0 if mode == "drop_b" else -1
    delta = write(fit, reports)
    if mode == "direct":
        return State(prefix, delta)
    lo, mid, hi = prefix
    return State((lo._replace(state=lo.state + delta), mid, hi), None)


def tick(stack, fit, old, word, index):
    """Consume the committed state and current token only, including layer four."""
    lo, mid, hi = old.caches
    x = stack.ctx.net.w["model.embed_tokens.weight"][word]
    lower = project(stack.nets[0], lo, x)
    delta = extra = None
    if old.residual is not None:
        delta = transport(lower, old.residual)
        extra = (delta * lower.q[..., None]).sum(-2) / math.sqrt(lower.q.size(-1))
    h1 = emit(stack.nets[0], 0, x, lower, extra)
    middle = project(stack.nets[1], mid, h1)
    h3 = emit(stack.nets[1], 2, h1, middle)
    hi, h4 = b.native(stack.nets[2], 4, hi, h3)
    state = State((lower.cache, middle.cache, hi), delta)
    return Record(
        state,
        h1,
        h3,
        h4,
        middle.key,
        middle.gate,
        middle.beta,
        classify(fit, h3, index),
    )


def decision_token(n):
    return torch.full((n,), 5, dtype=torch.long)


@torch.no_grad()
def policy(stack, fit, prefix, x, ask1, ask2, mode):
    carrier = "off" if mode == "base" else ("literal" if mode == "reset" else mode)
    state = begin(prefix, fit, x.reports, carrier)
    first = tick(stack, fit, state, decision_token(len(x.prefix)), 0)
    a = b.classify(first.logit)
    z = ask1(a)
    after = first.next
    if mode == "reset":
        after = tick(stack, fit, State(prefix, None), decision_token(len(a)), 0).next
    second = tick(stack, fit, after, token(a, z), 1)
    action = b.classify(second.logit)
    return Observation(a, z, action, ask2(action)), (first, second)


def calibration(train, logged_z):
    # Only verified past A, BZ and the report of the actually logged action.
    targets = torch.stack((train.labels.first, train.labels.second * logged_z), 1)
    return b.classify((targets * train.x.reports).sum(0))


def calibrated(x, signs, ask1, ask2):
    first, second = (x.reports.long() * signs).T
    z = ask1(first)
    action = second * z
    return Observation(first, z, action, ask2(action))


class Prepared(NamedTuple):
    x: torch.Tensor
    raw: torch.Tensor
    gate: torch.Tensor
    axis: torch.Tensor


def prepare(stack, prefix, actions, answers):
    lo = prefix[0]
    timeline = []
    out = []
    for word in (decision_token(len(actions)), token(actions, answers)):
        x = stack.ctx.net.w["model.embed_tokens.weight"][word]
        step = project(stack.nets[0], lo, x)
        timeline.append(step)
        q = step.q / math.sqrt(step.q.size(-1))
        for earlier in reversed(timeline):
            q = reverse(earlier, q)
        out.append(Prepared(x, b.raw(step, step.cache), step.gate, q))
        lo = step.cache
    return out


def training_hidden(stack, middle, known, delta, idx):
    """Upper inputs still depend on both learned writes via ordinary layers."""
    n0, n2 = stack.nets[:2]
    mid = g.cache.Cache(middle.tail[idx], middle.state[idx])
    histories = []
    for row in known:
        raw = row.raw[idx]
        if delta is not None:
            raw = raw + (row.axis[idx][..., None] * delta).sum(-2)
        h1 = g.post(n0, 0, row.x[idx], row.gate[idx], raw, Counter())
        mid, h3 = b.native(n2, 2, mid, h1)
        histories.append(h3)
    return histories


def learn(stack, initial, train, valid, logged_z, enable):
    fit = Model(*(v.detach().clone().requires_grad_() for v in initial))
    optim = torch.optim.Adam(fit, lr=0.025)
    prefix = setup(stack, train.x)
    check = setup(stack, valid.x)
    known = prepare(stack, prefix, train.logged, logged_z)
    n = len(train.x.prefix)
    if n % BATCH:
        raise ValueError("full deterministic mini-batches required")
    if not enable:
        fixed = training_hidden(stack, prefix[1], known, None, slice(None))
    best = (-1, -1)
    choices = []
    for step in range(1, max(CHECKPOINTS) + 1):
        i = (step - 1) * BATCH % n
        idx = slice(i, i + BATCH)
        if enable:
            h = training_hidden(
                stack, prefix[1], known, write(fit, train.x.reports[idx]), idx
            )
        else:
            h = [z[idx] for z in fixed]
        optim.zero_grad(set_to_none=True)
        loss = sum(
            F.softplus(-y[idx] * classify(fit, h[j], j)).mean()
            for j, y in enumerate((train.labels.first, train.labels.second))
        )
        loss.backward()
        optim.step()
        if step in CHECKPOINTS:
            pred, _ = policy(
                stack,
                fit,
                check,
                valid.x,
                valid.device.first,
                valid.device.second,
                "literal" if enable else "base",
            )
            rank = (
                int((pred.b == valid.labels.second).sum()),
                int((pred.a == valid.labels.first).sum()),
            )
            choices.append({"step": step, "second": rank[0], "first": rank[1]})
            if rank > best:
                best = rank
                chosen = step
                result = Model(*(z.detach().clone() for z in fit))
    return result, {"chosen": chosen, "checkpoints": choices}


def logical(state):
    lo, mid, hi = state.caches
    if state.residual is not None:
        lo = lo._replace(state=lo.state + state.residual)
    return lo, mid, hi


def error(x, y):
    d = (x - y).abs().reshape(len(x), -1).amax(1)
    if not torch.isfinite(d).all():
        raise ArithmeticError("nonfinite comparison")
    return {"maximum": float(d.max()), "changed": int((d > TOL).sum())}


def difference(a, b):
    result = {
        key: error(getattr(a, key), getattr(b, key)) for key in Record._fields[1:]
    }
    for h, x, y in zip(t.SITES, logical(a.next), logical(b.next), strict=True):
        result[f"matrix{h}"] = error(x.state, y.state)
        result[f"tail{h}"] = error(x.tail, y.tail)
    return result


def grade(pred, labels):
    def hits(obs):
        return {
            "first": obs.a == labels.first,
            "second": obs.b == labels.second,
            "both": (obs.a == labels.first) & (obs.b == labels.second),
            "answer": obs.y == labels.answer,
        }

    base = hits(pred["literal"])
    return {
        name: {
            k: {
                "hits": int(v.sum()),
                "fixed": int((base[k] & ~v).sum()),
                "lost": int((~base[k] & v).sum()),
            }
            for k, v in hits(obs).items()
        }
        for name, obs in pred.items()
    }


@torch.no_grad()
def evaluate(stack, fit, plain, signs, test):
    prefix = setup(stack, test.x)
    args = (prefix, test.x, test.device.first, test.device.second)
    obs = {}
    records = {}
    for mode in ("literal", "direct", "off", "drop_b", "negate_b", "reset", "base"):
        obs[mode], records[mode] = policy(
            stack, plain if mode == "base" else fit, *args, mode
        )
    obs["calibrated"] = calibrated(test.x, signs, test.device.first, test.device.second)
    # Fixed-history comparison only: hold the collected (a,z), issue no tests.
    chosen = obs["literal"]
    no_write = tick(
        stack, fit, State(prefix, None), decision_token(len(test.x.prefix)), 0
    )
    replay = tick(stack, fit, no_write.next, token(chosen.a, chosen.z), 1)
    first, second = records["literal"]
    checks = {
        "fixed_history": difference(second, replay),
        "first": difference(first, no_write),
        "exact_first": difference(first, records["direct"][0]),
        "exact_second": difference(second, records["direct"][1]),
    }
    altered = int((b.classify(replay.logit) != chosen.b).sum())
    mismatch = {
        k: int((x != y).sum())
        for k, x, y in zip(Observation._fields, chosen, obs["direct"], strict=True)
    }
    return {
        "n": len(chosen.a),
        "tests_per_policy": 2 * len(chosen.a),
        "metrics": grade(obs, test.labels),
        "fixed_second_changes": altered,
        "exact_mismatch": mismatch,
        "checks": checks,
    }


def run(plan, index):
    polarity = (1 if index < 2 else -1, 1 if index % 2 == 0 else -1)
    stack = t.make(plan["network"])
    train = draw(plan["train"], 512, 16, polarity, True)
    valid = draw(plan["selection"], 128, 20, polarity)
    initial = initialize(plan["parameters"])
    feedback = train.device.first(train.logged)
    signs = calibration(train, feedback)
    fit, decision = learn(stack, initial, train, valid, feedback, True)
    plain, base = learn(stack, initial, train, valid, feedback, False)
    test = draw(plan["test"], 256, 24, polarity)
    return {
        "seeds": plan,
        "polarity": polarity,
        "estimated": signs.tolist(),
        "selection": {"write": decision, "base": base},
        "result": evaluate(stack, fit, plain, signs, test),
    }


def summarize(rows):
    def collect(values, key):
        if isinstance(values[0], dict):
            return {k: collect([z[k] for z in values], k) for k in values[0]}
        return max(values) if key == "maximum" else sum(values)

    total = collect(rows, "")
    for policy, paths in total["metrics"].items():
        for key, items in paths.items():
            gaps = [r["metrics"][policy][key] for r in rows]
            gain = [item["fixed"] - item["lost"] for item in gaps]
            items["leave_network"] = sum(gain) - max(gain)
    total["max_exact"] = max(
        v["maximum"]
        for k, record in total["checks"].items()
        if k.startswith("exact_")
        for v in record.values()
    )
    total["expanded_ok"] = total["max_exact"] <= TOL and not any(
        total["exact_mismatch"].values()
    )
    total["strict_gain"] = all(
        total["metrics"][policy][goal]["leave_network"] > 0
        for policy in ("calibrated", "direct")
        for goal in ("second", "answer")
    )
    return total


if __name__ == "__main__":
    seeds = audit_seeds(MASTERS)
    t.setup()
    rows = [run(plan, i) for i, plan in enumerate(seeds)]
    print(
        json.dumps(
            {
                "rows": rows,
                "summary": summarize([r["result"] for r in rows]),
                "tol": TOL,
                "accounting": {
                    "seed_count": sum(map(len, seeds)),
                    "ordinary_cache_elements": 504,
                    "direct_residual_elements": 24,
                    "past_logged_first_per_net": 512,
                    "test_checks_per_device": 2,
                    "note": "Uniforms paired across policies. Only chosen reports are returned. Fixed-history replay receives no new outcome. Audit traces are excluded from state counts.",
                },
            },
            sort_keys=True,
            allow_nan=False,
        )
    )
