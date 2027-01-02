"""BOWFIN. A report-conditioned rank-one residual before a nonlinear block."""

import json
import math

import rtm_repair_memodaydory_damselfish as d
import torch

f, o, D = d.f, d.o, d.D
# Extra trainable parameters checkpointed with each arm's readout.
PARTNERS = {"native": "uv", "old": "tensor", "early": "early_uv"}


def schedule(base, count=8):
    rows = d.schedule(base, count)
    used = []
    for row in rows:
        row["uv"] = row["net"] + 40
        for seeds in row.values():
            used.extend(seeds.values() if isinstance(seeds, dict) else (seeds,))
    if len(set(used)) != len(used) or not all(base <= k < base + 1000 for k in used):
        raise ValueError("seed overlap")
    return rows


def draw(seeds, basis, n):
    def sample(key, limit, *shape):
        return torch.randint(limit, (n, *shape), generator=f.rng(seeds[key]))

    r = sample("r", 2)
    t = r ^ (sample("sharing", 8) == 0).long()
    report = r ^ (sample("error", 8) == 0).long()
    signs = 2 * sample("signs", 2, 2).to(D) - 1
    x = 1.5 * (signs @ basis) + f.rand(f.rng(seeds["noise"]), n, 8)
    return d.World(
        d.Inputs(x, 1 - 2 * report.to(D)),
        signs,
        torch.stack((r, t), 1),
        seeds["question"],
    )


def residual(h, report, uv):
    u, v = uv
    return h + (report * (h @ u))[:, None] * v


def transform(h, report, uv):
    """Apply one of two dense matrices to each input column vector."""
    u, v = uv
    change = torch.outer(v, u)
    eye = torch.eye(8, dtype=D)
    matrices = torch.stack((eye + change, eye - change))
    return torch.bmm(matrices[(report < 0).long()], h[:, :, None]).squeeze(-1)


def contracted(uv, head):
    """Collapse an immediate read into two report-specific affine functions."""
    u, v = uv
    effect = (v @ head[:8]) * u
    shift = torch.cat((effect, head.new_zeros(1)))
    return torch.stack((head + shift, head - shift))


def upper(stack, h):
    """Run actual layers 2 and 3 using the original prefix at layer 2."""
    prefix = f.prefix(stack, len(h))[1]
    step = o.project(stack.nets[1], prefix, h)
    return step.cache, o.emit(stack.nets[1], 2, h, step)


def route(stack, clean, report, uv, direct=False):
    h = (transform if direct else residual)(clean.h1, report, uv)
    cache, h3 = upper(stack, h)
    return d.Trace(clean.low, cache, h, h3)


def initialize(env):
    params = d.initialize(env)
    uv = 0.05 * f.rand(f.rng(env["uv"]), 2, 8)
    params["uv"] = uv.requires_grad_()
    # Match initializations, with independent updates and checkpoint selection.
    for new, src in (
        ("old", "native"),
        ("early", "native"),
        ("early_uv", "uv"),
        ("h1", "hidden"),
    ):
        params[new] = params[src].detach().clone().requires_grad_()
    return params


def controls(stack, data, h1, h3, params):
    result = d.controls(data, h3, params)
    result["h1"] = d.conditional(h1, data.report, params["h1"])
    result["old"] = d.linear(d.route(stack, data, params["tensor"]).h3, params["old"])
    early = residual(h1, data.report, params["early_uv"])
    result["early"] = d.linear(early, params["early"])
    return result


def scores(stack, data, h1, h3, params):
    result = controls(stack, data, h1, h3, params)
    shifted = residual(h1, data.report, params["uv"])
    result["native"] = d.linear(upper(stack, shifted)[1], params["native"])
    return result


def train(stack, env, training, validation):
    data, y = training
    holdout, target = validation
    if len(y) % d.BATCH or not len(y):
        raise ValueError("whole cyclic batches required")
    if any(w.requires_grad for net in stack.nets for w in net.w.values()):
        raise ValueError("frozen backbone required")
    params = initialize(env)
    opt = torch.optim.Adam(list(params.values()), lr=0.03)
    with torch.no_grad():
        clean = d.route(stack, data)
        held = d.route(stack, holdout)
    selected, chosen, losses = {}, {}, []
    for step in range(1, max(d.CHECKPOINTS) + 1):
        offset = (step - 1) * d.BATCH % len(y)
        index = slice(offset, offset + d.BATCH)
        opt.zero_grad(set_to_none=True)
        values = scores(
            stack, data.batch(index), clean.h1[index], clean.h3[index], params
        )
        # Each loss and Adam update acts on disjoint parameters.
        sum(d.loss(value, y[index]) for value in values.values()).backward()
        opt.step()
        if step in d.CHECKPOINTS:
            with torch.no_grad():
                values = scores(stack, holdout, held.h1, held.h3, params)
                row = {k: float(d.loss(v, target)) for k, v in values.items()}
                for k, value in row.items():
                    if not math.isfinite(value):
                        raise ArithmeticError("nonfinite validation loss")
                    if k not in chosen or value < chosen[k]["loss"]:
                        chosen[k] = {"step": step, "loss": value}
                        selected[k] = params[k].detach().clone()
                        if k in PARTNERS:
                            other = PARTNERS[k]
                            selected[other] = params[other].detach().clone()
                losses.append({"step": step, "loss": row})
    return selected, {"chosen": chosen, "checkpoints": losses}


def replay(stack, clean, report, params):
    result = route(stack, clean, report, params["uv"])
    score = d.linear(result.h3, params["native"])
    return result, score, f.sign(score)


@torch.no_grad()
def commit(stack, data, params):
    old = tuple(tuple(v.clone() for v in c) for c in stack.prev)
    clean = d.route(stack, data)
    # The first token prior to intervention is independent of the report.
    # Reuse that exact pre-intervention state, never a post-edit state.
    before = replay(stack, clean, data.report, params)
    corrected = replay(stack, clean, data.edited().report, params)
    withdrawn = replay(stack, clean, data.edited().edited().report, params)
    reapplied = replay(stack, clean, data.edited().edited().edited().report, params)
    d.restored(before, withdrawn)
    d.restored(corrected, reapplied)
    native, score, bit = before
    direct = route(stack, clean, data.report, params["uv"], direct=True)
    raw = controls(stack, data, clean.h1, clean.h3, params)
    raw["direct"] = d.linear(direct.h3, params["native"])
    raw["remove"] = d.linear(clean.h3, params["native"])
    raw["early_direct"] = d.conditional(
        clean.h1, data.report, contracted(params["early_uv"], params["early"])
    )
    bits = {
        "native": bit,
        "inverse": corrected[2],
        **{k: f.sign(v) for k, v in raw.items()},
    }
    d.check_clean(stack, data, clean)
    f.check(stack.prev, old)
    diff = d.changes(native, direct)
    diff["score"] = o.error(score, raw["direct"])
    diff["early_score"] = o.error(raw["early"], raw["early_direct"])
    return bits, {
        "ordinary_preserved": len(bit),
        "restored": len(bit),
        "reapplied": len(bit),
        "edited_bits": int((bit != corrected[2]).sum()),
        "edited_scores": int((score != corrected[1]).sum()),
        "edited_matrix2": o.error(native.middle.state, corrected[0].middle.state),
        "write_effect": d.changes(native, clean),
        "direct_error": diff,
        "early_disagreement": int((bits["early"] != bits["early_direct"]).sum()),
    }


def trial(env):
    stack = o.t.make(env["net"])
    basis = d.axes(env["axes"])

    def examples(split, n):
        world = draw(env[split], basis, n)
        return world.visible, d.reveal(world)[1]

    params, meta = train(stack, env, examples("train", 512), examples("valid", 128))
    test = draw(env["test"], basis, 512)
    bits, checks = commit(stack, test.visible, params)
    groups = d.evaluate(test, bits)
    return {"seeds": env, "training": meta, "audit": checks, "groups": groups}


def study(envs):
    rows = [trial(env) for env in envs]
    audit = d.audit(rows)
    audit["early_disagreement"] = sum(
        row["audit"]["early_disagreement"] for row in rows
    )
    return {
        "rows": rows,
        "groups": d.summary(rows),
        "audit": audit,
        "change_threshold": o.TOL,
        "trainable_counts": {
            "native": 25,
            "old": 33,
            "retrain": 9,
            "input": 18,
            "h1": 18,
            "hidden": 18,
            "early": 25,
        },
        "note": "FP64. A positive report denotes source A. Native applies the rank-one residual after layer 1 and runs layers 2 and 3. Direct applies one of I +/- v u^T before those layers. Old retrains the layer 0 write. Input, h1 and hidden train report-specific readouts on x, ordinary h1 and ordinary h3. Early jointly trains the residual and an immediate readout, with early_direct its exact contraction. Report edits start from the unchanged h1. The one logical bit is fixed before the query. Gaps, fixes and losses favor native. Equal steps and batch sizes do not imply equal parameter or execution costs.",
    }


if __name__ == "__main__":
    o.t.setup()
    print(
        json.dumps(
            study(schedule(2705001)),
            sort_keys=True,
            allow_nan=False,
            separators=(",", ":"),
        )
    )
