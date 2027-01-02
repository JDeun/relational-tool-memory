"""BROLGA. Learned reliability and feedback on new synthetic two-command tasks."""

import json
from typing import NamedTuple

import rtm_repair_memodaydory_grassbird as g
import torch


class History(NamedTuple):
    old: torch.Tensor
    now: torch.Tensor
    mode: torch.Tensor
    response: torch.Tensor


class Batch(NamedTuple):
    x: torch.Tensor
    h: History
    context: torch.Tensor
    labels: torch.Tensor
    conflict: torch.Tensor


def sample(seed, n, axis, *, swap=False, training=False):
    rng = torch.Generator().manual_seed(seed)

    def draw(*shape):
        return torch.randint(8, shape, generator=rng)

    def bit():
        return draw(n) % 2

    def sign():
        return 2 * bit() - 1

    def evidence(level, m):
        bias = sign() * (1 + 2 * level)
        return 2 * (draw(n, m) < (4 + bias[:, None])).long() - 1

    mode, level, source, context = bit(), bit(), sign(), bit().bool()
    old = evidence(level, 4)
    current = evidence((level + mode + int(swap)) % 2, 4)
    h = History(old, current[:, :3].clone(), mode, current[:, 3] * source)
    a, b = sign(), sign()
    a = torch.stack([a, -a], 1)
    b = b[:, None].expand_as(a)
    bits = torch.stack([a, b], 2)
    other = torch.where(context[:, None], a * b, a)
    noise = torch.randn(n, 1, 2, 8, dtype=g.D, generator=rng)
    x = noise + 1.25 * bits[:, :, :, None] * axis
    task = Batch(
        x.flatten(0, 1),
        h,
        context.repeat_interleave(2),
        torch.where(source[:, None] > 0, b, other) > 0,
        b != other,
    )
    return (task, source) if training else task


def features(h, pooled):
    m = h.now.sum(1)
    cell = (m.abs() == 3).long()
    if not pooled:
        cell = cell + 2 * (3 * h.mode + h.old.sum(1).abs() // 2)
    return cell, m.sign() * h.response


def learn(h, source, pooled):
    ix, cue = features(h, pooled)
    n = torch.bincount(ix, minlength=2 if pooled else 12)
    k = torch.bincount(ix[cue == source], minlength=len(n))
    return (2 * k - n).clamp_min(0).double() / (n + 2)


def signal(h, coeff):
    ix, cue = features(h, len(coeff) == 2)
    return (coeff[ix] * cue).repeat_interleave(2)


def changes(h, kind):
    z = h.now.clone()
    if kind == "direction":
        z = -z
    elif kind == "strength":
        idx = (z != z.sum(1).sign()[:, None]).long().argmax(1)
        z[torch.arange(len(z)), idx] *= -1
    else:
        raise ValueError(kind)
    return h.now * z


def apply(h, delta):
    return h._replace(now=h.now * delta)


def axis_fit(batch):
    y = 2 * batch.labels.flatten().double() - 1
    v = (y[:, None] * batch.x.sum(1)).mean(0)
    return v / v.norm()


def paths(net, batch, d, coeff, pool):
    x, h, ctx = batch.x, batch.h, batch.context
    r = signal(h, coeff)
    alt = signal(h, pool)
    base = g.run(net, x, d, r, ctx)
    direct = g.run(net, x, d, r, ctx, g.expansion)
    err = g.maximum(base, direct)
    assert err < g.TOL
    dense = torch.full_like(base.route, 4)
    plain = g.run(net, x, d, r, ctx, route=dense, write=False)
    b = g.dot(x[:, 1], d)
    p = (1.25 * g.dot(x[:, 0], d)).tanh()
    feedback = (1.25 * g.dot(plain.first, d)).tanh()
    raw = g.combine(p, b, r, ctx)
    output = torch.cat(
        [plain.last, r[:, None], raw[:, None], g.combine(feedback, b, r, ctx)[:, None]],
        1,
    )
    features = {
        "write": base.last,
        "removed": g.run(net, x, d, r, ctx, route=base.route, write=False).last,
        "reversed": g.run(net, x, d, -r, ctx).last,
        "zero": g.run(net, x, d, r * 0, ctx).last,
        "blind": g.run(net, x, d, r, ctx, blind=True).last,
        "dense": g.run(net, x, d, r, ctx, route=dense).last,
        "native": plain.last,
        "pooled_write": g.run(net, x, d, alt, ctx).last,
        "output": output,
        "expanded": direct.last,
    }
    rules = {
        "raw": raw,
        "pooled": g.combine(p, b, alt, ctx),
        "feedback_sum": g.combine(feedback, b, r, ctx),
    }
    return base, features, rules, err


def design(x):
    return torch.cat([x, x.new_ones(len(x), 1)], 1)


def fit(x, target):
    x = design(x)
    return torch.linalg.solve(
        x.T @ x + torch.eye(x.shape[1], dtype=g.D),
        x.T @ (2 * target.flatten().double() - 1),
    )


def masks(batch, r):
    c = batch.conflict.flatten()
    ctx = batch.context
    mode = batch.h.mode.repeat_interleave(2) > 0
    return {
        "all": torch.ones_like(c),
        "conflict": c,
        "agree": ~c,
        "product": ctx,
        "simple": ~ctx,
        "product_conflict": ctx & c,
        "simple_conflict": ~ctx & c,
        "mode0": ~mode,
        "mode1": mode,
        "signal0": r == 0,
        "negative": r < 0,
        "positive": r > 0,
    }


def contrast(before, after, target, mask):
    old = before == target
    new = after == target
    return {
        "n": int(mask.sum()),
        "before": int((mask & old).sum()),
        "after": int((mask & new).sum()),
        "fixed": int((mask & ~old & new).sum()),
        "lost": int((mask & old & ~new).sum()),
    }


def restored(a, b):
    return all(torch.equal(x, y) for x, y in zip(a, b, strict=True))


def repairs(net, batch, d, coeff, beta, clean, kind, regions):
    x, h, ctx = batch.x, batch.h, batch.context
    delta = changes(h, kind)
    damaged = apply(h, delta)
    corrected = apply(damaged, delta)
    withdrawn = apply(corrected, delta)
    replay = apply(withdrawn, delta)
    assert (
        restored(h, corrected) and restored(h, replay) and restored(damaged, withdrawn)
    )

    def read(history, lock=None, backend=g.mat_step):
        return g.run(net, x, d, signal(history, coeff), ctx, backend, route=lock)

    def classify(trace):
        return design(trace.last) @ beta > 0

    dirty = read(damaged)
    fixed = read(corrected)
    locked = read(corrected, dirty.route)
    locked_false = read(damaged, clean.route)
    assert (
        restored(clean, fixed)
        and restored(fixed, read(replay))
        and restored(dirty, read(withdrawn))
    )
    assert torch.equal(classify(clean), classify(read(replay)))
    for history, lock, trace in (
        (damaged, None, dirty),
        (corrected, dirty.route, locked),
        (damaged, clean.route, locked_false),
    ):
        direct = read(history, lock, g.expansion)
        assert g.maximum(direct, trace) < g.TOL
        assert torch.equal(classify(direct), classify(trace))
    r = signal(h, coeff)
    bad = signal(damaged, coeff)
    if kind == "direction":
        assert torch.equal(r, -bad) and torch.equal(dirty.route, clean.route)
    else:
        assert (r * bad >= 0).all()
    y = batch.labels.flatten()

    def raw(sig):
        p = (1.25 * g.dot(x[:, 0], d)).tanh()
        return g.combine(p, g.dot(x[:, 1], d), sig, ctx) > 0

    comp = {
        "true": (classify(dirty), classify(fixed)),
        "true_locked": (classify(dirty), classify(locked)),
        "false": (classify(clean), classify(dirty)),
        "false_locked": (classify(clean), classify(locked_false)),
        "true_raw": (raw(bad), raw(r)),
    }
    return {
        "rerouted": int((dirty.route != fixed.route).sum()),
        "changed_signal": int((r != bad).sum()),
        "strict_strength": int(((r * bad > 0) & (r != bad)).sum()),
        "changed_write": int((dirty.written != fixed.written).any(1).sum()),
        "comparisons": {
            k: {
                z: contrast(old, new, y, mask)
                for z, mask in {
                    **regions,
                    "both_nonzero": (r * bad != 0) & (r != bad),
                }.items()
            }
            for k, (old, new) in comp.items()
        },
    }


def evaluate(net, batch, d, coeff, pool, weights):
    trace, xs, scores, err = paths(net, batch, d, coeff, pool)
    for name, z in xs.items():
        scores[name] = design(z) @ weights["write" if name == "expanded" else name]
    err = max(err, (scores["write"] - scores["expanded"]).abs().max().item())
    preds = {k: y > 0 for k, y in scores.items()}
    assert err < g.TOL and torch.equal(preds["write"], preds["expanded"])
    y = batch.labels.flatten()
    regions = masks(batch, signal(batch.h, coeff))
    metrics = {}
    for name, guess in preds.items():
        diff = ((preds["write"] == y).long() - (guess == y).long()).view(-1, 2).sum(1)
        metrics[name] = {
            "pairs": int((guess == y).view(-1, 2).all(1).sum()),
            "best_delta": int(diff.max()),
            "contrast": {
                z: contrast(guess, preds["write"], y, mask)
                for z, mask in regions.items()
            },
        }
    routes = trace.route.bincount(minlength=4).tolist()
    return {
        "max_error": err,
        "routes": routes,
        "projection_dots": sum(
            t * g.cost(i)["projection_dots"] for i, t in enumerate(routes)
        ),
        "arms": metrics,
        "repairs": {
            k: repairs(net, batch, d, coeff, weights["write"], trace, k, regions)
            for k in ("direction", "strength")
        },
    }


def trial(seed):
    cfg, w, _ = g.fixture(seed, rows=1, length=2)
    net = g.Dory(cfg, w, g.recurrent)
    rng = torch.Generator().manual_seed(seed + 30000)
    axis = torch.randn(8, generator=rng, dtype=g.D)
    axis = axis / axis.norm()
    train, source = sample(seed + 40000, 2048, axis, training=True)
    coeff = learn(train.h, source, False)
    pool = learn(train.h, source, True)
    d = axis_fit(train)
    _, features, _, _ = paths(net, train, d, coeff, pool)
    weights = {k: fit(z, train.labels) for k, z in features.items() if k != "expanded"}
    return {
        mode: evaluate(
            net,
            sample(seed + offset, 512, axis, swap=(mode == "swap")),
            d,
            coeff,
            pool,
            weights,
        )
        for mode, offset in [("keep", 50000), ("swap", 60000)]
    }


def combine(items, key=None):
    v = items[0]
    if isinstance(v, dict):
        return {k: combine([x[k] for x in items], k) for k in v}
    if isinstance(v, list):
        return list(map(sum, zip(*items, strict=True)))
    return max(items) if key in ("best_delta", "max_error") else sum(items)


def study(seeds):
    results = [trial(s) for s in seeds]
    summary = combine(results)
    for item in summary.values():
        margins = []
        for name, arm in item["arms"].items():
            counts = arm["contrast"]["all"]
            margin = counts["fixed"] - counts["lost"]
            arm["worst_leave_one_out"] = margin - arm["best_delta"]
            if name != "write":
                margins.extend([margin, arm["worst_leave_one_out"]])
        item["gate"] = min(margins) > 0
    return {
        "summary": summary,
        "seeds": list(seeds),
        "trials": results,
        "checks": [
            "independent_expansion",
            "record_restoration",
            "state_and_decision_replay",
        ],
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(
        json.dumps(
            study(range(4401201, 4401205)), sort_keys=True, separators=(",", ":")
        )
    )
