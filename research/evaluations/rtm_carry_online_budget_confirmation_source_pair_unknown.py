"""R5690. Plan with an unknown accuracy and frozen model readouts, then change the rate law."""

import numpy as np
import rtm_carry_online_budget_confirmation_source_pair_stop as trial

source, check, paid, cost = trial.source, trial.check, trial.paid, trial.cost
base = paid.base
REG = "1368deca3220e7b8a98e39d1e32045d7a0d7c535"
LOCK = "87a661c5d029dc5f7afc82db12b0e3c1f7f0b608f13a882dfb40af8e3f098ea6"
DEST = check.ROOT / "rtm-autoresearch-5690-confirmation-source-pair_unknown.json"
RAW = DEST.with_suffix(".npz")
ARMS = base.ARMS
CONTROLS = base.CONTROLS
DEPTH, OLD, RECENT = np.nonzero(trial.MASK)
LENGTH = trial.LENGTH
SIZES = trial.SIZES
PRICE = trial.sweep.PRICE
COST = PRICE / LENGTH
PRIOR = trial.PRIOR
NAMES = base.old.NAMES
SEEDS = base.old.old.live.fusion.SEEDS
GATES = ("adaptive", "meets", "close", "unique", "sharedClose", "sharedUnique")


def uniform(order=18):
    nodes, w = np.polynomial.legendre.leggauss(order)
    x = (nodes + 1) / 2
    return x, w / 2


def lookup(pair, y, n):
    # Only use the report counts to enumerate the future events. Current
    # predictions see a frozen pair read for each of the n reports.
    if (
        pair.shape != (10, 32, 2)
        or y.shape != (32,)
        or not ((y == 0) | (y == 1)).all()
        or not ((pair >= 0) & (pair <= 1)).all()
    ):
        raise ValueError("Invalid pair mapping or labels")
    hits = np.arange(n + 1)[:, None]
    ones = np.where(y, hits, n - hits)
    mapped = (n - ones) * pair[:, None, :, 0] + ones * pair[:, None, :, 1]
    k = np.concatenate((mapped, ones[None].astype(float)))
    if not ((0 <= k) & (k <= n)).all():
        raise ArithmeticError("Invalid effective count")
    return k


def events(pair, y, n):
    # Output per realized integer hit count. A fractional neural count
    # is used in the forecaster only, never as a likelihood for observed votes.
    k = lookup(pair, y, n)

    def logrise(x):
        v = x[..., None] + np.arange(21)
        v[..., 0] = 1.0
        return np.cumsum(np.log(v), axis=-1)

    a, b = logrise(k), logrise(n - k)
    truth = y[None, None, :, None, None]
    signal = cost.FLIP + (1 - 2 * cost.FLIP) * truth
    rows = []
    for d in range(9):
        h = np.arange(9)[:, None] + np.arange(5 + d)

        def logs(u, v, h=h, d=d):
            x = u[..., h] + v[..., 12 + d - h]
            return np.logaddexp(np.log(0.8) + x, np.log(0.2) + x[..., ::-1, :])

        pred = np.exp(-np.logaddexp(0.0, logs(b, a) - logs(a, b)))
        check_now, p0, p1 = cost._decision(pred, np.asarray(cost.PRICES))
        checked = (1 - signal) * (p0 - truth) ** 2 + signal * (p1 - truth) ** 2
        pre = (pred - truth) ** 2
        total = (
            np.where(check_now, checked[..., None], pre[..., None])
            + check_now * cost.PRICES
        )
        rows.append(total.mean(2).reshape(len(ARMS), n + 1, -1, 2))
    return np.concatenate(rows, axis=2).transpose(0, 2, 1, 3)


def latent(events, rates):
    # Conditional event cost for each accuracy, before future n and price.
    active = []
    for n, x in events.items():
        active.append(
            np.einsum(
                "ahk,qk->ahq", x.mean(-1), trial.binomial(n, rates), optimize=True
            )
        )
    return np.mean(active, axis=0)


def plan(events):
    # Only training-law information enters this step. The 18 nodes integrate
    # products of degree at most 8+12+12 exactly, up to floating-point error.
    q, weight = uniform()
    points = trial.support(q, weight)
    post, root = trial.history(points)
    likelihood = post.reshape(len(DEPTH), 2, len(q)).sum(1)
    utility = latent(events, q)
    stop = np.einsum("hq,ahq->ah", likelihood, utility)
    hit = trial.blank(likelihood @ q)
    policies = [trial.solve(trial.blank(row), hit) for row in stop]
    values, decisions, farther = (np.stack(x) for x in zip(*policies, strict=True))
    backward = np.einsum("alij,ij->al", values[:, :, 0, :, :5], root)
    # Independently integrate the continuous-prior risk by forward recursion.
    mass = propagate(decisions, q)
    score, count = integrate(mass, utility, weight)
    errors = abs(score @ PRIOR - backward)
    if errors.max() > 1e-12:
        raise ArithmeticError("Backward/forward uniform-prior disagreement")
    return {
        "stop": stop,
        "hit": hit,
        "policy": decisions,
        "values": values,
        "farther": farther,
        "backward": backward,
        "priorCount": count,
        "priorError": errors,
    }


def propagate(policies, rates):
    if policies.ndim != 5 or policies.shape[1:] != (4, 9, 9, 13):
        raise ValueError("Missing policy decisions")
    a = len(policies)
    x = trial.forward(policies.reshape(-1, 9, 9, 13), rates)
    return x[..., trial.MASK].reshape(a, len(LENGTH), 2, len(rates), len(DEPTH))


def integrate(mass, utility, weights):
    count = np.einsum("alrqh,q,h->alr", mass, weights, DEPTH, optimize=True)
    current = np.einsum("alrqh,ahq,q->alr", mass, utility, weights, optimize=True)
    return current + count * COST[None, :, None], count


def fixed(events, rates):
    # Retain query size and price to replay the R5688 arrays elementwise.
    path = trial.fixed_flow(rates)[..., trial.MASK] / len(rates)
    values = []
    for n, x in events.items():
        out = np.einsum(
            "ahkp,qk,rqh->ahrp", x, trial.binomial(n, rates), path, optimize=True
        )
        values.append(np.stack([out[:, DEPTH == d].sum(1) for d in range(9)], 1))
    return np.stack(values, 2)


def assess(events, decisions, rates):
    # New rate grid is disclosed only to this evaluator.
    mass = propagate(decisions, rates)
    w = np.ones(len(rates)) / len(rates)
    cells = latent(events, rates)
    score, count = integrate(mass, cells, w)
    common, matched = integrate(np.broadcast_to(mass[-1:], mass.shape), cells, w)
    np.testing.assert_array_equal(score[-1], common[-1])
    np.testing.assert_allclose(
        matched, np.broadcast_to(count[-1:], count.shape), rtol=0, atol=1e-12
    )
    bins = np.einsum("alrqh,hd,q->alrd", mass, np.eye(9)[DEPTH], w, optimize=True)
    np.testing.assert_allclose(bins @ trial.DEPTH, count, rtol=0, atol=1e-12)
    return {
        "scores": score,
        "shared": common,
        "count": count,
        "histogram": bins,
        "fixed": fixed(events, rates),
    }


def compare(v, caps, lower):
    own = v["scores"]
    shared = v["shared"]
    weighted = own @ PRIOR
    matched = shared @ PRIOR
    if (np.minimum(weighted, matched) < lower - 1e-12).any():
        raise AssertionError("Exceeded known-law ceiling")
    fixed_cost = v["fixed"].mean((3, 5)) @ PRIOR
    fixed_paid = fixed_cost[:, :, :, None] + np.outer(trial.DEPTH, COST)
    gain = fixed_paid.min(2) - weighted
    best = fixed_paid.argmin(2)
    index = [ARMS.index(k) for k in CONTROLS]

    def advantage(loss):
        return loss[:, index] - loss[:, :1]

    a, b = advantage(weighted), advantage(matched)
    meets = (
        np.concatenate((own[:, 0], own[:, 0].mean(-1, keepdims=True)), -1) <= caps
    ).all(-1)
    improves = (gain[:, 0] >= -0.0001).all(1) & ((gain[:, 0] >= 0.0001).sum(1) >= 2)
    flags = np.stack(
        (
            improves,
            meets[:, 2:].all(1),
            (abs(a[:, 0]) <= 0.001).all(1),
            (a >= 0.0001).all((1, 2)),
            (abs(b[:, 0]) <= 0.001).all(1),
            (b >= 0.0001).all((1, 2)),
        ),
        axis=1,
    )
    doc = {
        "weighted": weighted.tolist(),
        "matched": matched.tolist(),
        "best": best.tolist(),
        "gain": gain.tolist(),
        "count": (v["count"] @ PRIOR).tolist(),
        "advantage": a.tolist(),
        "sharedAdvantage": b.tolist(),
        "meets": meets.tolist(),
        "flags": flags.tolist(),
        "auditMax": float(v["priorError"].max()),
    }
    return doc, flags


def report():
    for path, sha in (
        (trial.DEST, LOCK),
        (paid.DEST, trial.LOCK),
        (base.old.DEST, base.LOCK),
    ):
        source.prev.verify(path, sha)
    cases, y, _ = base.old.inputs()
    with np.load(trial.RAW) as v, np.load(paid.RAW) as reference:
        lower = v["total"] @ PRIOR
        caps = reference["caps"]
    doc = {
        "run": 5690,
        "source": LOCK,
        "registration": REG,
        "prior": PRIOR.tolist(),
        "sizes": SIZES,
        "prices": cost.PRICES,
        "length": LENGTH.tolist(),
        "rates": trial.old.RATES,
        "fields": GATES,
        "arms": ARMS,
        "controls": CONTROLS,
        "names": NAMES,
        "seeds": SEEDS,
        "lower": lower.tolist(),
        "caps": caps.tolist(),
        "axes": {
            "history": "depth oldHits recentHits, C order without padding for validHistory",
            "scores": "seed arm length regime, including verification cost",
            "shared": "as scores, shared direct stopping",
            "fixed": "seed arm depth size regime price, before extra charge",
            "stop": "seed arm validHistory",
            "histogram": "seed arm length regime depth",
            "policy": "seed arm length history true=continue",
            "values": "seed arm length history",
            "farther": "seed arm length history",
            "hit": "seed history",
            "backward": "seed arm length",
            "count": "seed arm length regime",
            "weighted": "seed arm length",
            "advantage": "seed control length",
            "flags": "seed gate",
            "meets": "seed length",
            "prefix": "qwen_ or gemma_",
        },
    }
    raw = {"cases": cases, "valid": trial.MASK, "lower": lower, "caps": caps}
    flags = []
    with np.load(paid.RAW) as ref, np.load(base.old.RAW) as f:
        for i, name in enumerate(NAMES):
            pair = f[name + "_pair"]
            np.testing.assert_array_equal(pair, base.old.catalog(i, cases))
            np.testing.assert_array_equal(pair, pair[:, :, np.arange(len(cases)) ^ 2])
            results = []
            for s in range(3):
                tables = {n: events(pair[s], y, n) for n in SIZES}
                learned = plan(tables)
                evals = assess(tables, learned["policy"], trial.RATES)
                results.append({**learned, **evals})
                print(name, s, flush=True)
            v = {k: np.stack([row[k] for row in results]) for k in results[0]}
            previous = ref[name + "_scores"][..., 3].transpose(0, 4, 1, 2, 3, 5)
            error = abs(v["fixed"][:, :, list(paid.sweep.EXTRA)] - previous).max()
            if error > 1e-12:
                raise ArithmeticError(f"Fixed policy mismatch {error}")
            doc[name], v["flags"] = compare(v, caps, lower)
            doc[name]["fixedError"] = float(error)
            flags.append(v["flags"])
            raw.update({name + "_" + k: x for k, x in v.items()})
    for k in ("policy", "scores", "values"):
        np.testing.assert_array_equal(raw["qwen_" + k][:, -1], raw["gemma_" + k][:, -1])
    doc["passed"] = dict(zip(GATES, np.stack(flags).all((0, 1)).tolist(), strict=True))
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
            "prior",
            "sizes",
            "prices",
            "length",
            "rates",
            "fields",
            "arms",
            "controls",
            "names",
            "seeds",
        ),
    )
