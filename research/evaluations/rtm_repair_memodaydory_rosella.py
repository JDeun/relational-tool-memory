"""ROSELLA. Certify a calibrated answer before paying for two mixer tokens."""

import json

import rtm_repair_memodaydory_woodstar as w
import torch
from rtm_repair_memodaydory_woodstar import c

SEEDS = range(7103101, 7103113)


def spectral(terms):
    def limits(sign):
        coefs = (sign * terms.coefficient).clamp_min(0)
        terms2 = coefs[:, None, None] * terms.up[:, :, None] * terms.up[:, None, :]
        tails = terms2.flip(0).cumsum(0).flip(0)
        return 8 * torch.linalg.eigvalsh(tails)[:, -1].clamp_min(0)

    return terms._replace(
        lower=torch.maximum(terms.lower, -limits(-1)),
        upper=torch.minimum(terms.upper, limits(1)),
    )


def interval(net, axis, terms, x, direct, source):
    # The first conditional coordinate disappears under the orthogonal projection.
    theta, bias = terms.ridge[:-1], terms.ridge[-1]
    axial = theta @ axis
    transverse = theta - axial * axis
    baseline = direct + bias + x @ transverse + axial * (2 * direct + source)
    key = c.g.P
    residual = (transverse @ net.w[key + "out_proj.weight"]) * net.w[
        key + "norm.weight"
    ]
    radius = 2 * residual.view(2, 4).norm(dim=1).sum()
    # Round outward. Any uncertain case is sent through the original mixer.
    pad = 1e-10 * (1 + terms.rounding_scale + radius + baseline.abs())
    lower = baseline - radius + terms.lower[0] - pad
    upper = baseline + radius + terms.upper[0] + pad
    return lower, upper


def take(row, mask):
    return type(row)(*(v[mask] for v in row))


def compute(ep, frame, table, net, weights, plain, tight):
    plan = c.decision(ep.data, frame, table, c.adapt(ep))
    buy = plan.gain > c.PRICE
    reply = ep.ask(buy)
    reading = c.read(plan, reply)
    lo, hi = interval(
        net, frame.shared, tight, ep.data.x[:, 1], reading.score, reading.source
    )
    need = buy & (lo <= 0) & (hi >= 0)
    before = reading.score > 0
    guess = before.clone()
    guess[buy] = lo[buy] > 0
    active = int(need.sum())
    used = fallback = 0
    if active:
        reduced = c.prefix(net, frame, take(ep.data, need), take(plan, need))
        h, _ = c.update(net, frame, reduced, take(reading, need), buy[need], "prem")
        pred, counts, fallback = w.selective(net, tight, h, reading.score[need])
        guess[need] = pred
        used = int(counts.sum()) + 13 * fallback

    # Independent dense verification after the early decisions are locked.
    state = c.prefix(net, frame, ep.data, plan)
    dense = c.apply(net, frame, state, plan, weights, reply)
    full = dense.score[buy]
    assert (lo[buy] <= full).all() and (full <= hi[buy]).all()
    target = reading.score[buy]
    folded = w.full(net, plain, dense.write, target)
    err = (full - folded).abs().max().item() if len(full) else 0.0
    assert err < 1e-9 and torch.equal(full > 0, folded > 0)
    assert torch.equal(guess, dense.score > 0)

    def count(terms):
        answer, n, backup = w.selective(net, terms, dense.write, target)
        assert torch.equal(answer, full > 0)
        return int(n.sum()) + 13 * backup

    old, refined = count(plain), count(tight)
    assert used <= refined <= old
    # Verify all spectral tails on every selected row.
    z = net.norm(dense.write)
    add = (z @ tight.up.T).relu().square() * tight.coefficient
    tails = add.flip(1).cumsum(1).flip(1)
    assert (tails >= tight.lower - 1e-10).all() and (tails <= tight.upper + 1e-10).all()
    return (
        before,
        guess,
        {
            "n": len(guess),
            "rows": int(buy.sum()),
            "mixer": active,
            "full": 13 * int(buy.sum()),
            "scalar": old,
            "spectral": refined,
            "actual": used,
            "backup": fallback,
            "max_error": err,
            "mismatches": int((guess != (dense.score > 0)).sum()),
        },
    )


def study():
    laws = {k: [] for k in c.LABELS}
    for seed in SEEDS:
        axes, frame, table, _ = c.w.train(seed, 35)
        net, weights = c.train(seed, axes, frame, table)
        plain = w.prepare(net, weights["write"])
        tight = spectral(plain)
        for j, label in enumerate(c.LABELS):
            ep, truth = c.episode(seed, j, axes, frame, table, False, 256)
            before, after, row = compute(ep, frame, table, net, weights, plain, tight)
            scores = c.w.b.contrast(before, after, truth.y, torch.ones_like(before))
            for k, y in (("initial_pairs", before), ("pairs", after)):
                scores[k] = int((y == truth.y).reshape(-1, 2).all(1).sum())
            laws[label].append({**row, **scores})
    summary = {k: c.aggregate(rows) for k, rows in laws.items()}
    raw = c.aggregate(list(summary.values()))
    mix = {
        key: sum(
            float(p) * row[key]
            for p, row in zip(c.PRIOR, summary.values(), strict=True)
        )
        for key in raw
        if key != "max_error"
    }
    return {
        "raw": raw,
        "weighted": mix,
        "by_law": summary,
        "seeds": list(SEEDS),
        "passed": raw["rows"] > raw["mixer"]
        and raw["actual"] < raw["scalar"]
        and not raw["mismatches"],
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, separators=(",", ":")))
