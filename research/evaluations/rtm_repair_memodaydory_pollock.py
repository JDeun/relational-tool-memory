"""POLLOCK. Transport a source score through the homogeneous key updates."""

import json
from collections import Counter
from fractions import Fraction
from typing import NamedTuple

import rtm_repair_memodaydory_sardine as s
import torch

f, o, D = s.f, s.o, s.D
GAPS = (0, 3, 8)
TINY = 1e-10


def schedule(base, count=16):
    rows = s.schedule(base, count)
    for row in rows:
        row["3"] = row.pop("2")
        row["8"] = row.pop("6")
    return rows


def draw(seeds, axis, gap, n):
    c = (2 * torch.randint(2, (n,), generator=f.rng(seeds["source"])) - 1).to(D)
    first = 2 * c[:, None] * axis + f.rand(f.rng(seeds["first"]), n, 8)
    middle = f.rand(f.rng(seeds["middle"]), n, gap, 8)
    last = f.rand(f.rng(seeds["last"]), n, 8)
    return torch.cat((first[:, None], middle, last[:, None]), 1), c


def outward(lo, hi):
    return torch.nextafter(lo, torch.full_like(lo, -torch.inf)), torch.nextafter(
        hi, torch.full_like(hi, torch.inf)
    )


def multiply(interval, x):
    a, b = interval
    left, right = a * x, b * x
    return outward(torch.minimum(left, right), torch.maximum(left, right))


def bound(interval, k, beta):
    """Enclose (I-beta k k^T)v, rounding each elementary operation outward."""
    lo, hi = multiply(interval, k)
    a, b = outward(lo[:, 0] + lo[:, 1], hi[:, 0] + hi[:, 1])
    a, b = outward(a + lo[:, 2], b + hi[:, 2])
    a, b = multiply((a, b), beta)
    a, b = multiply((a[:, None], b[:, None]), k)
    return outward(interval[0] - b, interval[1] - a)


def exact_sign(operations, index):
    """Resolve an ambiguous enclosure with exact dyadic keys and gates."""
    v = [Fraction(1), Fraction(0), Fraction(0)]
    for keys, betas in operations:
        k = list(map(Fraction, keys[index].tolist()))
        beta = Fraction(float(betas[index]))
        coeff = beta * sum(a * b for a, b in zip(k, v, strict=True))
        v = [a - coeff * b for a, b in zip(v, k, strict=True)]
    return int(v[0] > 0) - int(v[0] < 0)


def certify(operations, n):
    # Every scalar exponential is strictly positive over the reals. Omit
    # decay here to separate a change of direction from numerical attenuation.
    unit = torch.zeros(n, 3, dtype=D)
    unit[:, 0] = 1
    bounds = (unit, unit)
    for k, beta in operations:
        bounds = bound(bounds, k, beta)
    lo, hi = bounds
    if not torch.isfinite(lo).all() or not torch.isfinite(hi).all() or (lo > hi).any():
        raise ArithmeticError("invalid orientation bounds")
    sign = (lo[:, 0] > 0).long() - (hi[:, 0] < 0).long()
    uncertain = (sign == 0).nonzero().flatten().tolist()
    for index in uncertain:
        sign[index] = exact_sign(operations, index)
    return sign, len(uncertain)


def full_step(state, step):
    """Use the actual all-head recurrent operator with zero value inputs."""
    v = state.new_zeros(*step.beta.shape, state.size(-1))
    return o.g.s.advance(state, step.decay, step.beta, step.key, v)


def direct_step(vector, step):
    """A separate implementation retaining exactly three first-head numbers."""
    vector = vector * step.decay[:, 0, None].exp()
    for k, beta in zip(
        step.key[:, :, 0].unbind(1), step.beta[:, :, 0].unbind(1), strict=True
    ):
        inner = (vector * k).sum(-1)
        vector = vector - k * (beta * inner)[:, None]
    return vector


def read(tap, column):
    """Temporary e_1 query. f.emit corrects gate polarity and projects back."""
    q = tap.step.q.clone()
    q[:, 0] = 0
    q[:, 0, 0] = 1
    return f.emit(tap._replace(step=tap.step._replace(q=q)), column)


class Track(NamedTuple):
    state: torch.Tensor
    direct: torch.Tensor
    operations: list
    max_error: float
    mismatch: int


def start(tap, score):
    state = torch.zeros_like(tap.step.cache.state)
    state[:, 0, 0, 0] = score
    vector = score.new_zeros(len(score), 3)
    vector[:, 0] = score
    return Track(state, vector, [], 0.0, 0)


def advance(track, step):
    state = full_step(track.state, step)
    vector = direct_step(track.direct, step)
    col = state[:, 0, :, 0]
    difference = float((col - vector).abs().max())
    if not torch.isfinite(state).all() or not torch.isfinite(vector).all():
        raise ArithmeticError("nonfinite transport")
    ops = list(
        zip(step.key[:, :, 0].unbind(1), step.beta[:, :, 0].unbind(1), strict=True)
    )
    return Track(
        state,
        vector,
        track.operations + ops,
        max(track.max_error, difference),
        track.mismatch + int((col != vector).any(1).sum()),
    )


def evaluate(track, tap, score, target, late, raw):
    column = track.state[:, 0, :, 0]
    saved = score.new_zeros(len(score), 3)
    saved[:, 0] = score
    projected = read(tap, column)
    frozen = read(tap, saved)
    direct = track.direct[:, 0]
    orientation, fallbacks = certify(track.operations, len(score))
    initial = f.sign(score)
    geometric = f.sign(score.sign() * orientation)
    native = f.sign(projected)
    baseline = f.sign(direct)
    pred = {
        "native": native,
        "direct": baseline,
        "initial": initial,
        "frozen": f.sign(frozen),
        "geometry": geometric,
        "late": late,
        "input": raw,
    }
    gate = tap.step.gate[:, 0]
    mismatch = native != baseline
    small = direct.abs() <= TINY
    gated = (direct * gate).abs() <= TINY
    norm = column.norm(dim=1)
    masks = {
        "rotated": orientation < 0,
        "exact_zero": orientation == 0,
        "initial_zero": score == 0,
        "direct_vs_initial": baseline != initial,
        "direct_vs_geometry": baseline != geometric,
        "projected_vs_geometry": native != geometric,
        "projected_vs_direct": mismatch,
        "mismatch_small": mismatch & small,
        "mismatch_small_gated": mismatch & gated,
        "mismatch_full_column": native != f.sign(column[:, 0]),
        "frozen_vs_initial": pred["frozen"] != initial,
        "tiny_first": small,
        "tiny_norm": norm <= TINY,
        "zero_norm": norm == 0,
        "gate_zero": gate == 0,
        "initial_sign_loss": initial != native,
    }
    return {
        "arms": s.metrics(pred, target),
        "counts": {
            **{k: int(v.sum()) for k, v in masks.items()},
            "exact_fallbacks": fallbacks,
            "full_direct_unequal_steps": track.mismatch,
        },
        "norm_sum": float(norm.sum()),
        "norm_min": float(norm.min()),
        "norm_max": float(norm.max()),
        "initial_abs_sum": float(score.abs().sum()),
        "max_vector_error": track.max_error,
        "max_first_on_mismatch": float(direct[mismatch].abs().max())
        if mismatch.any()
        else 0.0,
    }


def trial(stack, axis, gap, seeds, train=512, valid=128, test=512):
    def samples(split, n):
        words, c = draw(seeds[split], axis, gap, n)
        features = s.extract(stack, words).features
        return {k: features[k] for k in (*s.SITES, "first", "input")}, c

    weights, meta, site = s.fit(samples("train", train), samples("valid", valid))
    words, target = draw(seeds["test"], axis, gap, test)
    first = words[:, 0]
    cache, taps, _ = f.ticket(
        stack, f.prefix(stack, test), first, torch.zeros_like(first)
    )
    score = first @ weights["first"]
    paths = {k: start(taps[k + "_0"], score) for k in s.SITES}
    # Neither future inputs nor their projected keys enter the initial write.
    for word in words[:, 1:].unbind(1):
        cache, taps, _ = f.ticket(stack, cache, word, torch.zeros_like(word))
        for k in s.SITES:
            paths[k] = advance(paths[k], taps[k + "_0"].step)
    selected = taps[site + "_0"]
    delayed = selected.h @ weights[site]
    late = f.sign(s.write(selected, delayed))
    raw = f.sign(words[:, -1] @ weights["input"])
    sites = {
        k: evaluate(paths[k], taps[k + "_0"], score, target, late, raw) for k in s.SITES
    }
    normal = f.prefix(stack, test)
    for word in words.unbind(1):
        normal = f.plain(stack, normal, word)
    f.check(cache, normal)
    return {
        "tools": test,
        "protected": test,
        "selected": site,
        "validation": meta,
        "sites": sites,
        "late_mismatch": int((late != f.sign(delayed)).sum()),
    }


def summary(rows):
    tools = sum(r["tools"] for r in rows)
    sites = {}
    for site in s.SITES:
        per = [r["sites"][site] for r in rows]
        arms = {}
        for arm in per[0]["arms"]:
            values = [p["arms"][arm] for p in per]
            differences = [v["fixed"] - v["lost"] for v in values]
            arms[arm] = {
                **{k: sum(v[k] for v in values) for k in values[0]},
                "gap": sum(differences),
                "loo": sum(differences) - max(differences),
            }
        sites[site] = {
            "arms": arms,
            "counts": {k: sum(p["counts"][k] for p in per) for k in per[0]["counts"]},
            "norm_min": min(p["norm_min"] for p in per),
            "norm_mean": sum(p["norm_sum"] for p in per) / tools,
            "initial_abs_mean": sum(p["initial_abs_sum"] for p in per) / tools,
            **{
                k: max(p[k] for p in per)
                for k in ("norm_max", "max_vector_error", "max_first_on_mismatch")
            },
        }
    return {
        "tools": tools,
        "protected": sum(r["protected"] for r in rows),
        "late_mismatch": sum(r["late_mismatch"] for r in rows),
        "selected": dict(Counter(r["selected"] for r in rows)),
        "sites": sites,
        "rows": rows,
    }


def study(envs):
    groups = {g: [] for g in GAPS}
    for env in envs:
        stack = o.t.make(env["net"])
        axis = s.direction(env["direction"])
        for gap in GAPS:
            groups[gap].append(trial(stack, axis, gap, env[str(gap)]))
    return {
        "seeds": envs,
        "groups": {str(g): summary(rows) for g, rows in groups.items()},
        "tiny_threshold": TINY,
        "note": "A single source score is written after the first token. All subsequent tokens including the final query update each site independently. Native reads the full-state column via a fixed temporary query. Direct tracks three scalars. Frozen skips all updates. Initial stores only the first sign. Late selects its site by validation MSE. Fixed, lost, gap and leave-one-out gaps favor native. Geometry removes positive scalar decay and encloses the product applied to e1 by outward rounding of FP64 keys and gates, resolving ambiguous cases with exact rational arithmetic. A negative first component counts as rotation. Tiny diagnostics do not change the positive tie rule. Tiny gated diagnostics use the absolute first component times the absolute gate. Unequal steps count tool-token pairs. These are separate memory controls.",
    }


if __name__ == "__main__":
    o.t.setup()
    print(
        json.dumps(
            study(schedule(2602001)),
            sort_keys=True,
            allow_nan=False,
            separators=(",", ":"),
        )
    )
