"""NIGHTJAR. Estimate asymmetric probe reliability, then test frozen Dory reads."""

import json
from fractions import Fraction as Q
from itertools import product
from math import comb, prod

import rtm_repair_memodaydory_kittiwake as k
import torch

u = k.u
SEEDS = tuple(range(1843101, 1843105))
GRID = tuple(
    tuple(Q(z, 8) for z in triple) for triple in product((1, 3, 5, 7), (5, 7), (5, 7))
)
COUNTS = tuple(range(6))
DIRECT = ("exact", "output", "plugin", "posterior", "majority")
METRICS = ("now", "later", "pooled", "both")


def likelihood(theta, i, n=5):
    """Joint mass for the channel and one ordered sequence with i A reports."""
    if not 0 <= i <= n:
        raise ValueError("invalid count")
    pi, a, b = theta
    return pi * a**i * (1 - a) ** (n - i), (1 - pi) * (1 - b) ** i * b ** (n - i)


def conditional(a, b):
    return a / (a + b)


def calibrate(counts):
    """Uniform environment prior, one fixed channel per five-report tool.

    Each count's binomial coefficient cancels from the normalized posterior.
    Never pool all reports under a single channel.
    """
    counts = tuple(counts)
    likelihoods = [
        prod((sum(likelihood(theta, i)) for i in counts), start=Q(1)) for theta in GRID
    ]
    total = sum(likelihoods)
    return tuple(w / total for w in likelihoods)


def mean_parameters(W):
    return tuple(
        sum(w * theta[j] for w, theta in zip(W, GRID, strict=True)) for j in range(3)
    )


def predictive(W, i, n=5):
    """Integrate joint masses, not posterior probabilities normalized per device."""
    masses = [likelihood(theta, i, n) for theta in GRID]
    return tuple(
        sum(w * row[j] for w, row in zip(W, masses, strict=True)) for j in range(2)
    )


def calibration_tools(rng, theta):
    """Sample device-specific unlabelled counts. Only these counts are returned."""
    pi, a, b = (int(8 * z) for z in theta)
    channel_a = torch.randint(8, (12, 1), generator=rng) < pi
    trials = torch.randint(8, (12, 5), generator=rng)
    return torch.where(channel_a, trials < a, trials >= b).sum(-1).tolist()


def forced(rng, n):
    """Separate training task. No actual device parameters or probe outcomes."""
    channel = torch.randint(2, (n,), generator=rng)
    num = torch.randint(4, (n,), generator=rng) + 1 + 4 * (channel == 0)
    p = num.to(k.DT) / 9
    return torch.stack((p, 1 - p), -1), u.SIGNS.T[channel]


def fit(stack, seed):
    """KITTIWAKE fit using only the independent forced interventions."""
    w, y = forced(torch.Generator().manual_seed(seed + 200), k.N)
    plain = k.drive(stack)
    keys = {idx: k.key_fit(q) for idx, q in plain.queries.items()}
    residuals = [
        [
            float(
                (plain.queries[i, h] @ keys[i, h] - u.SIGNS[k.CONFLICT, 0]).abs().max()
            )
            for h in k.SITES
        ]
        for i in range(2)
    ]
    x, early = {}, {}
    for h in k.SITES:
        now = k.drive(stack, 0, h, keys[0, h], w)
        later = k.drive(stack, 1, h, keys[1, h], w)
        x[h] = torch.stack((now.hidden[0], later.hidden[1]))
        early[h] = now.hidden[1]
    target = y[:, k.CONFLICT]
    votes, route = k.choose(x, target)
    x["early"] = torch.stack((x[route[0]][0], early[route[1]]))
    clean = plain.hidden.expand(-1, len(w), -1, -1)
    x["output"] = u.interactions(clean[:, :, k.CONFLICT], w)
    heads = {key: [u.fit(z, target) for z in values] for key, values in x.items()}
    heads["base"] = [u.fit(z, y) for z in clean]
    return k.Model(plain.hidden, keys, votes, route, heads, residuals)


def channel_rule(probabilities):
    choose_b = torch.tensor([int(p < Q(1, 2)) for p in probabilities], dtype=torch.long)
    return u.SIGNS.T[choose_b].expand(2, -1, -1)


def predict(stack, model, probabilities):
    """No test channels, answers, or device identities enter any readout."""
    probabilities = tuple(probabilities)
    if not probabilities or any(not 0 <= p <= 1 for p in probabilities):
        raise ValueError("expected A probabilities")
    w = torch.tensor([(float(p), float(1 - p)) for p in probabilities], dtype=k.DT)
    current = k.selected(stack, model, w)
    pred, delta = k.predict(stack, model, current)
    # Discard KITTIWAKE's floating-point comparison; break exact ties on A.
    del pred["channel"]
    pred["posterior"] = channel_rule(probabilities)
    return pred, delta


def law(theta):
    joint = [tuple(comb(5, i) * z for z in likelihood(theta, i)) for i in COUNTS]
    if sum(map(sum, joint)) != 1:
        raise ArithmeticError("invalid count distribution")
    return joint


def expectation(hits, joint):
    """hits[h,t,i,s] shares the same hidden channel h across both queries."""

    def average(values):
        totals = values.sum(-1).tolist()
        return (
            sum(
                p * totals[h][i]
                for i, row in enumerate(joint)
                for h, p in enumerate(row)
            )
            / 4
        )

    now = average(hits[:, 0])
    later = average(hits[:, 1])
    return {
        "now": now,
        "later": later,
        "pooled": (now + later) / 2,
        "both": average(hits.all(dim=1)),
    }


def score(pred, theta):
    """The actual environment is available only here, after all predictions."""
    joint = law(theta)
    oracle = channel_rule(conditional(*z) for z in joint)
    methods = {**pred, "oracle": oracle}
    hits = {
        key: values[None] == u.SIGNS.T[:, None, None, :]
        for key, values in methods.items()
    }
    metrics = {key: expectation(value, joint) for key, value in hits.items()}
    for values in metrics.values():
        if any(values[q] > metrics["oracle"][q] for q in METRICS):
            raise ArithmeticError("exceeds known-device upper bound")
    old, new = hits["majority"], hits["selected"]
    fixes = expectation(~old & new, joint)["pooled"]
    losses = expectation(old & ~new, joint)["pooled"]
    if fixes - losses != metrics["selected"]["pooled"] - metrics["majority"]["pooled"]:
        raise ArithmeticError("incorrect decomposition")
    return {
        "accuracy": {
            method: {q: str(v) for q, v in row.items()}
            for method, row in metrics.items()
        },
        "fixed": str(fixes),
        "lost": str(losses),
        "mismatch": {
            name: int((pred["selected"] != v).sum())
            for name, v in methods.items()
            if name != "selected"
        },
    }


def inputs(counts):
    W = calibrate(counts)
    mean = mean_parameters(W)
    return (
        [conditional(*predictive(W, i)) for i in COUNTS],
        [conditional(*likelihood(mean, i)) for i in COUNTS],
    )


@torch.no_grad()
def audit(seed):
    stack = k.t.make(seed)
    model = fit(stack, seed)
    rng = torch.Generator().manual_seed(seed + 100)
    counts = [calibration_tools(rng, t) for t in GRID]
    full, plugin = [], []
    for row in counts:
        posterior, plug = inputs(row)
        full.extend(posterior)
        plugin.extend(plug)
    pred, err = predict(stack, model, full)
    pred["plugin"] = channel_rule(plugin)
    pred["majority"] = channel_rule([Q(i, 5) for i in COUNTS] * len(GRID))
    if any(
        v.shape != (2, 6 * len(GRID), 4) or not bool((v.abs() == 1).all())
        for v in pred.values()
    ):
        raise ArithmeticError("incomplete predictions")
    rows = []
    for j, theta in enumerate(GRID):
        ids = slice(6 * j, 6 * j + 6)
        values = {key: v[:, ids] for key, v in pred.items()}
        rows.append(
            {
                "index": j,
                "counts": counts[j],
                "posterior_A": [i for i, p in enumerate(full[ids]) if p >= Q(1, 2)],
                "plugin_A": [i for i, p in enumerate(plugin[ids]) if p >= Q(1, 2)],
                **score(values, theta),
            }
        )
    return {
        "seed": seed,
        "route": model.route,
        "validation": model.counts.tolist(),
        "max_abs": err,
        "environments": rows,
    }


def summarize(cases):
    # Omit the entire environment across all seeds, not a single prompt.
    cells = list(zip(*(row["environments"] for row in cases), strict=True))
    names = list(cells[0][0]["accuracy"])

    def mean(xs):
        values = [Q(x) for x in xs]
        return sum(values) / len(values)

    def group(rows):
        return {
            key: {q: mean(row["accuracy"][key][q] for row in rows) for q in METRICS}
            for key in names
        }

    def render(metrics):
        return {
            key: {q: str(value) for q, value in row.items()}
            for key, row in metrics.items()
        }

    environments = [group(rows) for rows in cells]
    all_rows = [item for rows in cells for item in rows]
    direct = {}
    for key in DIRECT:
        differences = [
            row["selected"]["pooled"] - row[key]["pooled"] for row in environments
        ]
        direct[key] = {
            "wins": sum(v > 0 for v in differences),
            "ties": sum(v == 0 for v in differences),
            "losses": sum(v < 0 for v in differences),
            "min_drop": str(
                (sum(differences) - max(differences)) / (len(differences) - 1)
            ),
            "mismatches": sum(row["mismatch"][key] for row in all_rows),
        }
    return {
        "accuracy": render(group(all_rows)),
        "by_environment": [
            render({key: row[key] for key in ("selected", *DIRECT, "oracle")})
            for row in environments
        ],
        "fixed": str(mean(row["fixed"] for row in all_rows)),
        "lost": str(mean(row["lost"] for row in all_rows)),
        "vs_direct": direct,
    }


def evaluate():
    cases = [audit(seed) for seed in SEEDS]
    return {
        "grid": [[str(x) for x in row] for row in GRID],
        "queries": u.QUERIES,
        "sites": k.SITES,
        "cases": cases,
        "summary": summarize(cases),
    }


if __name__ == "__main__":
    k.t.setup()
    print(
        json.dumps(evaluate(), sort_keys=True, separators=(",", ":"), allow_nan=False)
    )
