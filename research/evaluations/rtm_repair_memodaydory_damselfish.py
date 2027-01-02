"""DAMSELFISH. An early report-conditioned matrix write before a one-bit answer."""

import json
import math
from typing import NamedTuple

import rtm_repair_memodaydory_needlefish as f
import torch
from torch.nn import functional as F

D, o = f.D, f.o
CHECKPOINTS = (32, 64, 96)
BATCH = 128


def schedule(base, count=8):
    keys = ("net", "axes", "tensor", "single", "pair")
    fields = ("r", "sharing", "error", "signs", "noise", "question")
    rows = []
    seeds = []
    for start in range(base, base + 50 * count, 50):
        env = dict(zip(keys, range(start, start + len(keys)), strict=True))
        seeds.extend(env.values())
        for i, name in enumerate(("train", "valid", "test")):
            first = start + 10 * (i + 1)
            env[name] = dict(
                zip(fields, range(first, first + len(fields)), strict=True)
            )
            seeds.extend(env[name].values())
        rows.append(env)
    if len(set(seeds)) != len(seeds) or not all(base <= v < base + 1000 for v in seeds):
        raise ValueError("overlapping seed schedule")
    return rows


def axes(seed):
    a, b = f.rand(f.rng(seed), 2, 8)
    u = a / a.norm()
    v = b - (b @ u) * u
    basis = torch.stack([u, v / v.norm()])
    if not torch.allclose(basis @ basis.T, torch.eye(2, dtype=D), atol=1e-12, rtol=0):
        raise ArithmeticError("basis")
    return basis


class Inputs(NamedTuple):
    x: torch.Tensor
    report: torch.Tensor

    def edited(self):
        return Inputs(self.x, -self.report)

    def batch(self, index):
        return Inputs(self.x[index], self.report[index])


class World(NamedTuple):
    visible: Inputs
    signs: torch.Tensor
    wiring: torch.Tensor
    query_seed: int


def draw(seeds, basis, n):
    def sample(name, k, *shape):
        return torch.randint(k, (n, *shape), generator=f.rng(seeds[name]))

    r = sample("r", 2)
    t = r ^ (sample("sharing", 4) == 0).long()
    reported = r ^ (sample("error", 8) == 0).long()
    signs = 2 * sample("signs", 2, 2).to(D) - 1
    x = 2 * (signs @ basis) + f.rand(f.rng(seeds["noise"]), n, 8)
    return World(
        Inputs(x, 1 - 2 * reported.to(D)),
        signs,
        torch.stack([r, t], 1),
        seeds["question"],
    )


def reveal(world):
    """Generate the delayed question only after all test decisions are committed."""
    n = len(world.signs)
    q = torch.randint(2, (n,), generator=f.rng(world.query_seed))
    source = world.wiring[torch.arange(n), q]
    y = world.signs[torch.arange(n), source]
    return q, y


class Trace(NamedTuple):
    low: object
    middle: object
    h1: torch.Tensor
    h3: torch.Tensor


def route(stack, data, tensor=None, mode="literal"):
    """No survey question, target or true wiring enters the backbone.

    In direct mode the added state below is reconstructed only for diagnostics.
    The predicted h1 uses the clean state and a separate pre-normalization sum.
    """
    if mode not in ("literal", "direct") or (mode == "direct" and tensor is None):
        raise ValueError("branch")
    n0, n2 = stack.nets[:2]
    lo, mid, _ = f.prefix(stack, len(data.x))
    if tensor is not None:
        delta = data.report[:, None, None, None] * tensor
        if mode == "literal":
            lo = lo._replace(state=lo.state + delta)
    lower = o.project(n0, lo, data.x)
    logical = lower.cache
    extra = None
    if mode == "direct":
        transported = o.transport(lower, delta)
        extra = (lower.q[..., None] * transported).sum(-2) / math.sqrt(lower.q.size(-1))
        logical = logical._replace(state=logical.state + transported)
    h1 = o.emit(n0, 0, data.x, lower, extra)
    middle = o.project(n2, mid, h1)
    h3 = o.emit(n2, 2, h1, middle)
    return Trace(logical, middle.cache, h1, h3)


def linear(x, head):
    return x @ head[:8] + head[8]


def conditional(x, report, heads):
    w = heads[(report < 0).long()]
    return f.dot(x, w[:, :8]) + w[:, 8]


def controls(data, clean, heads):
    return {
        "retrain": linear(clean, heads["retrain"]),
        "input": conditional(data.x, data.report, heads["input"]),
        "hidden": conditional(clean, data.report, heads["hidden"]),
    }


def loss(score, y):
    return F.softplus(-score * y).mean()


def initialize(env):
    tensor = 0.05 * f.rand(f.rng(env["tensor"]), 4, 3, 2)
    single = 0.05 * f.rand(f.rng(env["single"]), 9)
    pair = 0.05 * f.rand(f.rng(env["pair"]), 2, 9)
    # Matched starting heads, independent parameters and Adam moments.
    return {
        k: v.clone().requires_grad_()
        for k, v in {
            "tensor": tensor,
            "native": single,
            "retrain": single,
            "input": pair,
            "hidden": pair,
        }.items()
    }


def scores(stack, data, clean, params):
    candidate = route(stack, data, params["tensor"])
    return {
        "native": linear(candidate.h3, params["native"]),
        **controls(data, clean, params),
    }


def train(stack, env, training, validation):
    data, y = training
    holdout, target = validation
    params = initialize(env)
    if any(w.requires_grad for net in stack.nets for w in net.w.values()):
        raise ValueError("frozen backbone required")
    if len(y) % BATCH:
        raise ValueError("whole cyclic batches required")
    with torch.no_grad():
        clean = route(stack, data).h3
        held_clean = route(stack, holdout).h3
    opt = torch.optim.Adam(list(params.values()), lr=0.03)
    selected = {}
    chosen = {}
    losses = []
    for step in range(1, max(CHECKPOINTS) + 1):
        start = (step - 1) * BATCH % len(y)
        idx = slice(start, start + BATCH)
        opt.zero_grad(set_to_none=True)
        logits = scores(stack, data.batch(idx), clean[idx], params)
        # No learned tensor belongs to two arms. Each receives its own mean loss.
        objective = sum(loss(value, y[idx]) for value in logits.values())
        objective.backward()
        opt.step()
        if step in CHECKPOINTS:
            with torch.no_grad():
                logits = scores(stack, holdout, held_clean, params)
                row = {
                    name: float(loss(value, target)) for name, value in logits.items()
                }
                for name, value in row.items():
                    if not math.isfinite(value):
                        raise ArithmeticError("validation loss")
                    if name not in chosen or value < chosen[name]["loss"]:
                        chosen[name] = {"step": step, "loss": value}
                        selected[name] = params[name].detach().clone()
                        if name == "native":
                            selected["tensor"] = params["tensor"].detach().clone()
                losses.append({"step": step, "loss": row})
    return selected, {"chosen": chosen, "checkpoints": losses}


@torch.no_grad()
def changes(left, right):
    return {
        name: o.error(a, b)
        for name, a, b in (
            ("matrix0", left.low.state, right.low.state),
            ("tail0", left.low.tail, right.low.tail),
            ("h1", left.h1, right.h1),
            ("matrix2", left.middle.state, right.middle.state),
            ("tail2", left.middle.tail, right.middle.tail),
            ("h3", left.h3, right.h3),
        )
    }


def check_clean(stack, data, clean):
    lo, mid, _ = f.prefix(stack, len(data.x))
    lo, h1 = o.b.native(stack.nets[0], 0, lo, data.x)
    mid, h3 = o.b.native(stack.nets[1], 2, mid, h1)
    f.check((clean.low, clean.middle), (lo, mid))
    if not f.equal(h1, clean.h1) or not f.equal(h3, clean.h3):
        raise ArithmeticError("ordinary outputs changed")


def replay(stack, data, params):
    branch = route(stack, data, params["tensor"])
    score = linear(branch.h3, params["native"])
    return branch, score, f.sign(score)


def restored(before, after):
    a, score, bits = before
    b, other, decisions = after
    f.check((a.low, a.middle), (b.low, b.middle))
    if not all(
        f.equal(u, v)
        for u, v in (
            (a.h1, b.h1),
            (a.h3, b.h3),
            (score, other),
            (bits, decisions),
        )
    ):
        raise ArithmeticError("replay failed")


@torch.no_grad()
def commit(stack, data, params):
    """Commit each output bit before the evaluator receives its question."""
    old = tuple(tuple(v.clone() for v in c) for c in stack.prev)
    clean = route(stack, data)
    before = replay(stack, data, params)
    corrected = replay(stack, data.edited(), params)
    withdrawn = replay(stack, data.edited().edited(), params)
    reapplied = replay(stack, data.edited().edited().edited(), params)
    restored(before, withdrawn)
    restored(corrected, reapplied)
    literal, score, bit = before
    expanded = route(stack, data, params["tensor"], "direct")
    direct = linear(expanded.h3, params["native"])
    raw = controls(data, clean.h3, params)
    raw.update(remove=linear(clean.h3, params["native"]), direct=direct)
    decisions = {
        "native": bit,
        "inverse": corrected[2],
        **{k: f.sign(v) for k, v in raw.items()},
    }
    check_clean(stack, data, clean)
    f.check(stack.prev, old)
    delta = changes(literal, expanded)
    delta["score"] = o.error(score, direct)
    return decisions, {
        "ordinary_preserved": len(bit),
        "restored": len(bit),
        "reapplied": len(bit),
        "edited_bits": int((bit != corrected[2]).sum()),
        "edited_scores": int((score != corrected[1]).sum()),
        "edited_matrix2": o.error(literal.middle.state, corrected[0].middle.state),
        "write_effect": changes(literal, clean),
        "direct_error": delta,
    }


def evaluate(world, decisions):
    q, target = reveal(world)
    r, t = world.wiring.T
    error = (world.visible.report < 0) != (r == 1)
    masks = {
        "all": torch.ones_like(error),
        "sensor0": q == 0,
        "sensor1": q == 1,
        "shared": r == t,
        "different": r != t,
        "correct": ~error,
        "error": error,
    }
    native = decisions["native"] == target
    groups = {}
    for label, mask in masks.items():
        arms = {}
        for key, pred in decisions.items():
            ok = pred == target
            arms[key] = {
                "hit": int((mask & ok).sum()),
                "fixed": int((mask & native & ~ok).sum()),
                "lost": int((mask & ~native & ok).sum()),
                "different": int((mask & (pred != decisions["native"])).sum()),
            }
        groups[label] = {"rows": int(mask.sum()), "arms": arms}
    return groups


def trial(env):
    stack = o.t.make(env["net"])
    basis = axes(env["axes"])

    def examples(split, n):
        world = draw(env[split], basis, n)
        return world.visible, reveal(world)[1]

    params, meta = train(stack, env, examples("train", 512), examples("valid", 128))
    test = draw(env["test"], basis, 512)
    decisions, checks = commit(stack, test.visible, params)
    groups = evaluate(test, decisions)
    return {"seeds": env, "training": meta, "audit": checks, "groups": groups}


def summary(rows):
    result = {}
    for group in rows[0]["groups"]:
        per = [r["groups"][group] for r in rows]
        arms = {}
        for name in per[0]["arms"]:
            values = [r["arms"][name] for r in per]
            gaps = [v["fixed"] - v["lost"] for v in values]
            arms[name] = {
                **{k: sum(v[k] for v in values) for k in values[0]},
                "gap": sum(gaps),
                "loo": sum(gaps) - max(gaps),
                "wins": sum(v > 0 for v in gaps),
                "losses": sum(v < 0 for v in gaps),
            }
        result[group] = {"rows": sum(v["rows"] for v in per), "arms": arms}
    return result


def audit(rows):
    per = [r["audit"] for r in rows]

    def pool(entries):
        return {
            "maximum": max(e["maximum"] for e in entries),
            "changed": sum(e["changed"] for e in entries),
        }

    return {
        **{
            k: sum(r[k] for r in per)
            for k in (
                "ordinary_preserved",
                "restored",
                "reapplied",
                "edited_bits",
                "edited_scores",
            )
        },
        "edited_matrix2": pool([r["edited_matrix2"] for r in per]),
        **{
            tag: {name: pool([r[tag][name] for r in per]) for name in per[0][tag]}
            for tag in ("direct_error", "write_effect")
        },
    }


def study(envs):
    rows = [trial(env) for env in envs]
    return {
        "rows": rows,
        "groups": summary(rows),
        "audit": audit(rows),
        "change_threshold": o.TOL,
        "note": "FP64 literal write before layer 0 in training, validation and evaluation. Positive report denotes source A. Each test question is drawn after predictions are committed. A tie is positive. Decisions represent one logical bit each. Saved source inputs, ordinary caches and audit traces do not feed the delayed answer. Remove uses the native head without a write. Inverse flips the observed report for both correct and incorrect reports. Retrain fits a fresh ordinary head. Input and hidden use separate readouts by report. Direct adds the transported effect before normalization. Gaps, leave-one-environment-out minima, fixes and losses use native as reference. Editing replays the same input with a flipped report. Parameter and transient memory are outside the one-bit constraint.",
    }


if __name__ == "__main__":
    o.t.setup()
    print(
        json.dumps(
            study(schedule(2701001)),
            sort_keys=True,
            allow_nan=False,
            separators=(",", ":"),
        )
    )
