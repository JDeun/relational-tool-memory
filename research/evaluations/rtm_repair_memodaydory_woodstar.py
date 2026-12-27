"""WOODSTAR. Stop evaluating a scalar ReLU-squared read when its sign is fixed."""

import json
from typing import NamedTuple

import rtm_repair_memodaydory_woodcreeper as c
import torch

SEEDS = range(7102801, 7102813)
WIDTH = 13
MODES = ("direct", "learned")


class Terms(NamedTuple):
    ridge: torch.Tensor
    up: torch.Tensor
    coefficient: torch.Tensor
    lower: torch.Tensor
    upper: torch.Tensor
    rounding_scale: torch.Tensor


def prepare(net, ridge):
    """Fold the ridge and the RMS weights once per wiring."""
    key = "model.layers.1."
    assert net.c["layer_types"][1] == "mlp" and net.c["rms_norm_eps"] > 0
    assert not any(key + "mixer." + k + "_proj.bias" in net.w for k in ("up", "down"))
    up = net.w[key + "mixer.up_proj.weight"] * net.w[key + "norm.weight"]
    down = net.w[key + "mixer.down_proj.weight"]
    assert up.shape == (WIDTH, 8) and ridge.shape == (9,)
    assert up.dtype == down.dtype == ridge.dtype == torch.float64
    coef = ridge[:-1] @ down
    # ReLU(u_j dot z)^2 is nonnegative and bounded by 8 ||u_j||^2.
    limit = 8 * up.square().sum(1)
    signed = coef * limit
    order = signed.abs().argsort(descending=True, stable=True)
    bound = signed[order]

    def tail(values):
        return values.flip(0).cumsum(0).flip(0)

    # Include the uncontracted absolute weights to cover cancellation in coef.
    scale = (ridge[:-1].abs() @ down.abs()) @ limit
    return Terms(
        ridge,
        up[order],
        coef[order],
        tail(bound.clamp_max(0)),
        tail(bound.clamp_min(0)),
        scale,
    )


def scalar(terms, h, direct):
    return direct + c.w.b.design(h) @ terms.ridge


def full(net, terms, h, direct):
    z = net.norm(h)
    return (
        scalar(terms, h, direct) + (z @ terms.up.T).relu().square() @ terms.coefficient
    )


def selective(net, terms, h, direct):
    """Read only active rows. This returns decisions, not calibrated scores."""
    assert h.dtype == direct.dtype == torch.float64
    score = scalar(terms, h, direct)
    guard = 1e-12 * (
        1
        + direct.abs()
        + c.w.b.design(h).abs() @ terms.ridge.abs()
        + terms.rounding_scale
    )
    active = torch.arange(len(h))
    used = torch.zeros_like(active)
    z = net.norm(h)
    assert (z.square().sum(1) <= 8 + 1e-12).all()
    for j in range(WIDTH):
        s = score[active]
        margin = guard[active]
        live = (s + terms.lower[j] <= margin) & (s + terms.upper[j] >= -margin)
        active = active[live]
        if active.numel() == 0:
            break
        value = z[active] @ terms.up[j]
        score[active] += terms.coefficient[j] * value.relu().square()
        used[active] += 1
    # Resolve a possible numerical tie in the original arithmetic order. Count
    # those dense rechecks separately, including their cost in actual terms.
    uncertain = score.abs() <= guard
    fallback = int(uncertain.sum())
    if fallback:
        last = net.layer(h[uncertain, None], 1)[:, 0]
        score[uncertain] = scalar(terms, last, direct[uncertain])
    return score > 0, used, fallback


def predict(net, frame, state, plan, weights, terms, ep, buy):
    response = ep.ask(buy)
    reading = c.read(plan, response)
    h, _ = c.update(net, frame, state, reading, buy, "prem")
    source = reading.score[buy]
    guessed = reading.score > 0
    guessed[buy], used, fallback = selective(net, terms, h, source)
    # The full paths are independent checks, never inputs to early stopping.
    reference = c.apply(net, frame, state, plan, weights, response, "write")
    assert torch.equal(reference.write, h)
    expanded = full(net, terms, h, source)
    error = (expanded - reference.score[buy]).abs().max().item() if len(h) else 0.0
    mismatches = int((guessed != (reference.score > 0)).sum())
    assert error < 1e-9 and mismatches == 0
    return reading.score > 0, guessed, used, fallback, error, mismatches


def grade(result, y):
    before, after, used, fallback, error, mismatches = result
    first, last = before == y, after == y
    hist = torch.bincount(used, minlength=WIDTH + 1).tolist()
    assert sum(hist) == len(used)
    return {
        "n": len(y),
        "before": int(first.sum()),
        "after": int(last.sum()),
        "fixed": int((last & ~first).sum()),
        "lost": int((first & ~last).sum()),
        "pairs_before": int(first.reshape(-1, 2).all(1).sum()),
        "pairs_after": int(last.reshape(-1, 2).all(1).sum()),
        "rows": len(used),
        "hist": hist,
        "full": WIDTH * len(used),
        "actual": int(used.sum()) + WIDTH * fallback,
        "fallback": fallback,
        "max_error": error,
        "mismatches": mismatches,
    }


def combine(rows, weights):
    assert len(weights) == len(rows)
    out = {}
    for key in rows[0]:
        if key == "hist":
            out[key] = [
                sum(p * row[key][j] for p, row in zip(weights, rows, strict=True))
                for j in range(WIDTH + 1)
            ]
        elif key == "max_error":
            out[key] = max(row[key] for row in rows)
        else:
            out[key] = sum(p * row[key] for p, row in zip(weights, rows, strict=True))
    assert out["after"] - out["before"] == out["fixed"] - out["lost"]
    assert (
        out["actual"]
        == sum(j * n for j, n in enumerate(out["hist"])) + WIDTH * out["fallback"]
    )
    out["saved_fraction"] = 1 - out["actual"] / out["full"] if out["full"] else None
    return out


def study(seeds=SEEDS):
    samples = {key: {law: [] for law in c.LABELS} for key in MODES}
    for seed in seeds:
        axes, frame, table, _ = c.w.train(seed, 35)
        net, weights = c.train(seed, axes, frame, table)
        terms = prepare(net, weights["write"])
        for j, law in enumerate(c.LABELS):
            ep, truth = c.episode(seed, j, axes, frame, table, False, 256)
            plan = c.decision(ep.data, frame, table, c.adapt(ep))
            state = c.prefix(net, frame, ep.data, plan)
            selectors = {
                "direct": plan.gain > c.PRICE,
                "learned": c.w.b.design(state.gate) @ weights["gate"] > c.PRICE,
            }
            for key, buy in selectors.items():
                result = predict(net, frame, state, plan, weights, terms, ep, buy)
                samples[key][law].append(grade(result, truth.y))
    summary = {}
    for key, data in samples.items():
        summary[key] = {
            "by_law": {
                law: combine(rows, [1] * len(seeds)) for law, rows in data.items()
            },
            "raw": combine(
                [r for rows in data.values() for r in rows],
                [1] * len(seeds) * len(c.LAWS),
            ),
            "weighted": combine(
                [r for rows in data.values() for r in rows],
                c.PRIOR.repeat_interleave(len(seeds)).tolist(),
            ),
        }
    return {"seeds": list(seeds), "width": WIDTH, "summary": summary}


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, separators=(",", ":")))
