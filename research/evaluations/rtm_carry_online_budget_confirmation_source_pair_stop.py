"""R5689. Determine whether to buy another independent, verified hit."""

import numpy as np
import rtm_carry_online_budget_confirmation_source_pair_paid as paid
import rtm_carry_online_budget_confirmation_source_pair_stop_audit as audit

source, check, cost, old, sweep = (
    paid.source,
    paid.check,
    paid.cost,
    paid.old,
    paid.sweep,
)
REG = "de14d73cb8e12debc3ab42cce869555ea6c5b879"
LOCK = "b01a362a650340b1f7fe66d870345c2bfbfe9055019f163c240df68845b06b67"
DEST = check.ROOT / "rtm-autoresearch-5689-confirmation-source-pair_stop.json"
RAW = DEST.with_suffix(".npz")
RATES = np.asarray(old.RATES)
SIZES = old.SIZES
LENGTH = np.asarray(sweep.LENGTH)
DEPTH = np.arange(9)
PRIOR = np.array([0.8, 0.2])
FIELDS = ("inspect", "before", "after", "total")
VALID = np.arange(13)[None, None, :] <= 4 + DEPTH[:, None, None]
MASK = np.broadcast_to(VALID, (9, 9, 13))


def support(rates, weights):
    rates, weights = map(np.asarray, (rates, weights))
    if (
        rates.ndim != 1
        or not ((rates > 0) & (rates < 1)).all()
        or weights.shape != rates.shape
        or not (weights > 0).all()
        or not abs(weights.sum() - 1) < 1e-12
    ):
        raise ValueError("Bad rate distribution")
    return np.stack(
        (
            np.concatenate((rates, 1 - rates)),
            np.tile(rates, 2),
            np.outer(PRIOR, weights).ravel(),
        ),
        1,
    )


def history(points):
    # Histories with equal counts have the same posterior, including histories
    # reaching a state by different paths. Combinatorial terms cancel.
    r, q, weight = points.T
    d, i, j = np.nonzero(MASK)
    a = r ** i[:, None] * (1 - r) ** (8 - i[:, None])
    b = q ** j[:, None] * (1 - q) ** (4 + d[:, None] - j[:, None])
    post = a * b * weight
    post /= post.sum(-1, keepdims=True)
    root = np.einsum("hi,hj,h->ij", binomial(8, r), binomial(4, q), weight)
    np.testing.assert_allclose(root.sum(), 1.0, rtol=0, atol=1e-13)
    return post, root


def binomial(n, rates):
    return np.stack([old.base.mass(n, q) for q in rates])


def blank(x):
    if x.shape[0] != MASK.sum():
        raise ValueError("Expected all reachable counts")
    result = np.zeros((*MASK.shape, *x.shape[1:]), dtype=x.dtype)
    result[MASK] = x
    return result


def terminal(points, sizes=SIZES):
    """Risk BEFORE learning the query size, price or individual reports."""
    post, root = history(points)
    q = points[:, 1]
    risk = []
    detail = {}
    for n in sizes:
        one = 0.5 * (post @ binomial(n, q))
        zero = one[:, ::-1]
        probability = one / (one + zero)
        detail[f"p{n}"] = probability

        def loss(a, b):
            return a * b / (a + b)

        e = cost.FLIP
        check_loss = loss(one * e, zero * (1 - e)) + loss(one * (1 - e), zero * e)
        no_check = loss(one, zero)
        use_check = check_loss[..., None] + (one + zero)[..., None] * cost.PRICES
        detail[f"act{n}"] = use_check < no_check[..., None]
        risk.append(np.minimum(no_check[..., None], use_check).sum(1))
    return blank(np.mean(risk, axis=(0, 2))), blank(post @ q), root, detail


def solve(stop, hit, price=sweep.PRICE, length=LENGTH):
    """Backward recursion. No true rate, future hit, query vote or price input."""
    if (
        stop.shape != MASK.shape
        or hit.shape != MASK.shape
        or not (np.isfinite(stop) & (stop >= 0)).all()
        or not ((hit >= 0) & (hit <= 1)).all()
        or not np.isfinite(price)
        or price < 0
        or not (length > 0).all()
    ):
        raise ValueError("Invalid policy inputs")
    values = np.zeros((len(length), *MASK.shape))
    action = np.zeros_like(values, dtype=bool)
    farther = np.zeros_like(values)
    values[:, -1] = stop[-1]
    for d in range(7, -1, -1):
        k = 5 + d
        p = hit[d, :, :k]
        next_stage = values[:, d + 1]
        future = (
            (1 - p) * next_stage[:, :, :k]
            + p * next_stage[:, :, 1 : k + 1]
            + (price / length)[:, None, None]
        )
        now = stop[d, :, :k]
        farther[:, d, :, :k] = future
        action[:, d, :, :k] = future < now
        values[:, d, :, :k] = np.minimum(now, future)
    return values, action, farther


def conditional(detail, rates, sizes=SIZES):
    # Independently integrate realized labels and both possible noisy signals
    # at every stopping history under each rate, before any policy weighting.
    values = []
    for n in sizes:
        p = detail[f"p{n}"]
        inspect, lo, hi = cost._decision(p, np.array(cost.PRICES))
        np.testing.assert_array_equal(inspect, detail[f"act{n}"])
        result = 0
        for y in (0, 1):
            mass = 0.5 * binomial(n, rates if y else 1 - rates)
            signal = cost.FLIP + (1 - 2 * cost.FLIP) * y
            before = (p - y) ** 2
            checked = signal * (hi - y) ** 2 + (1 - signal) * (lo - y) ** 2
            after = np.where(inspect, checked[..., None], before[..., None])
            by_vote = np.stack(
                (
                    inspect,
                    np.broadcast_to(before[..., None], after.shape),
                    after,
                    after + inspect * cost.PRICES,
                ),
                axis=-1,
            )
            result += np.einsum("qk,hkpf->hqpf", mass, by_vote, optimize=True)
        values.append(result)
    return np.stack(values, axis=2)


def fixed_flow(rates):
    # Each depth is a separate fixed policy.
    f = np.zeros((2, len(rates), *MASK.shape))
    for regime in range(2):
        past = binomial(8, rates if regime == 0 else 1 - rates)
        for d in DEPTH:
            f[regime, :, d, :, : 5 + d] = (
                past[:, :, None] * binomial(4 + d, rates)[:, None, :]
            )
    return f


def forward(action, rates):
    # Keep each true rate and regime separate until after propagation.
    roots = fixed_flow(rates)
    flow = np.zeros((len(action), *roots.shape))
    flow[:, :, :, 0] = roots[None, :, :, 0]
    q = rates[:, None, None]
    for d in range(8):
        k = 5 + d
        current = flow[:, :, :, d, :, :k]
        move = current * action[:, None, None, d, :, :k]
        current -= move
        nxt = flow[:, :, :, d + 1]
        nxt[..., :k] += (1 - q) * move
        nxt[..., 1 : k + 1] += q * move
    np.testing.assert_allclose(flow.sum((3, 4, 5)), 1.0, rtol=0, atol=1e-12)
    return flow


def report():
    source.prev.verify(paid.DEST, LOCK)
    source.prev.verify(sweep.DEST, paid.LOCK)
    with np.load(sweep.RAW) as v:
        reference = v["scores"][:, :, 80]
        caps = v["caps"]
    points = support(RATES, np.ones(len(RATES)) / len(RATES))
    stop, hit, root, detail = terminal(points)
    values, decisions, farther = solve(stop, hit)
    cells = conditional(detail, RATES)
    # All fixed-count policies 0..8, kept at the original granularity.
    depth = np.nonzero(MASK)[0]
    fixed = np.einsum(
        "rqh,hqnpf,hd->dnprf",
        fixed_flow(RATES)[..., MASK],
        cells,
        np.eye(9)[depth],
        optimize=True,
    ) / len(RATES)
    np.testing.assert_allclose(fixed[list(sweep.EXTRA)], reference, rtol=0, atol=1e-12)
    f = forward(decisions, RATES)
    paths = audit.flow(decisions, RATES)
    np.testing.assert_allclose(f, paths, rtol=0, atol=1e-12)
    hist = f.sum((-1, -2)).mean(2)
    count = hist @ DEPTH
    price = sweep.PRICE / LENGTH
    loss = np.einsum(
        "lrqh,hqf->lrf", f[..., MASK], cells.mean((2, 3)), optimize=True
    ) / len(RATES)
    total = loss[..., 3] + price[:, None] * count
    backward = np.einsum("lij,ij->l", values[:, 0, :, :5], root)
    error = float(abs(total @ PRIOR - backward).max())
    if error > 1e-12:
        raise ArithmeticError("Forward and backward risks do not agree")
    paid_fixed = (
        fixed[..., 3].mean((1, 2))[None] + price[:, None, None] * DEPTH[None, :, None]
    )
    weighted = paid_fixed @ PRIOR
    best = weighted.argmin(1)
    gain = weighted.min(1) - backward
    if (gain < -1e-12).any():
        raise ArithmeticError("Suboptimal Bellman policy")
    meets = np.column_stack((total, total.mean(1))) <= caps
    doc = {
        "run": 5689,
        "registration": REG,
        "source": LOCK,
        "reference": paid.LOCK,
        "prior": PRIOR.tolist(),
        "length": LENGTH.tolist(),
        "price": sweep.PRICE,
        "rates": old.RATES,
        "sizes": SIZES,
        "prices": cost.PRICES,
        "fields": FIELDS,
        "best": best.tolist(),
        "fixedMinimum": weighted.min(1).tolist(),
        "gain": gain.tolist(),
        "weighted": backward.tolist(),
        "total": total.tolist(),
        "meanAdditional": count.tolist(),
        "weightedAdditional": (count @ PRIOR).tolist(),
        "stopProbability": hist.tolist(),
        "caps": caps.tolist(),
        "meets": meets.tolist(),
        "passes": bool((gain >= 0.0001).sum() >= 2),
        "riskError": error,
        "flowError": float(abs(f - paths).max()),
        "fixedError": float(abs(fixed[list(sweep.EXTRA)] - reference).max()),
        "axes": {
            "history": "depth oldHits totalRecentHits, padded to 9 by 9 by 13",
            "valid": "C-order valid history mask",
            "points": "latent state by old rate, current rate, probability",
            "root": "oldHits initialRecentHits",
            "p": "p{size} validHistory positiveVoteCount",
            "act": "act{size} validHistory positiveVoteCount currentPrice",
            "cells": "validHistory actualRate size currentPrice field",
            "stop": "history, risk before current query",
            "hit": "history, next hit probability",
            "values": "length history",
            "farther": "length history, zero at depth 8",
            "decisions": "length history true=continue",
            "flow": "length regime actualRate history terminal probability",
            "fixed": "depth size currentPrice regime field before extra charge",
            "fixedPaid": "length depth regime",
            "total": "length regime after charge",
            "meets": "length by stay, reverse, average",
            "stopProbability": "length regime depth",
            "loss": "length regime field before extra charge",
        },
    }
    raw = dict(
        valid=MASK,
        points=points,
        root=root,
        stop=stop,
        hit=hit,
        values=values,
        farther=farther,
        decisions=decisions,
        flow=f,
        cells=cells,
        fixed=fixed,
        fixedPaid=paid_fixed,
        total=total,
        loss=loss,
        **detail,
    )
    return doc, raw


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    source.store_results(
        *report(),
        DEST,
        (
            "run",
            "registration",
            "source",
            "reference",
            "prior",
            "length",
            "price",
            "sizes",
            "rates",
            "prices",
            "fields",
        ),
    )
