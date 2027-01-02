"""FLICKER. Decode a learned three-condition interaction from protected evidence."""

import json
from fractions import Fraction as Q
from itertools import product
from typing import NamedTuple

import rtm_repair_memodaydory_magpie as m
import torch

DT = m.k.DT
SEEDS = tuple(range(1869101, 1869105))
REGIMES = ((100, Q(3, 4)), (200, Q(3, 4)), (300, Q(0)), (400, Q(-3, 4)))
N = 512
REPORTS = (3, 3, 1)
T = sum(REPORTS)
RATES = (Q(3, 4), Q(3, 4), Q(5, 8))


def generate(seed, n, start, rho):
    rng = torch.Generator().manual_seed(seed)
    ab = 2 * torch.randint(2, (n, 2), generator=rng) - 1
    aligned = torch.randint(8, (n,), generator=rng) < int(4 * (1 + rho))
    c = ab.prod(1) * (2 * aligned.long() - 1)
    hidden = torch.cat((ab, c[:, None]), 1)
    index = torch.tensor([0, 0, 0, 1, 1, 1, 2])
    match = torch.randint(8, (n, T), generator=rng) < torch.tensor(
        [6, 6, 6, 6, 6, 6, 5]
    )
    reports = 2 * index + (hidden[:, index] * (2 * match.long() - 1) > 0).long()
    prefix = torch.randint(start, start + 8, (n, 1), generator=rng)
    filler = torch.randint(12, (n, 12), generator=rng)
    return m.Trial(torch.cat((prefix, reports, filler), 1), hidden)


def support(words):
    # External direct route: token frequencies for the seven events only.
    hist = torch.nn.functional.one_hot(words[:, 1 : T + 1], 6).sum(1).reshape(-1, 3, 2)
    return hist[:, :, 1] - hist[:, :, 0]


def protect(stack, words, idx):
    cache = m.advance(stack, m.k.t.expand(stack.prev[0], len(words)), words[:, 0])
    cache = m.patch(cache, idx, torch.zeros((len(words), 3), dtype=DT))
    for time, word in enumerate(words[:, 1:].T):
        old = m.slots(cache, idx)
        if time < T:
            value = 2 * (word % 2) - 1
            old[torch.arange(len(word)), word // 2] += m.STEP * value.to(DT)
        cache = m.advance(stack, cache, word)
        cache = m.patch(cache, idx, old)
    return cache


def positive(counts):
    return (counts.to(DT) + torch.tensor(REPORTS, dtype=DT)) / 2


class Model(NamedTuple):
    rates: tuple
    rho: Q
    slope: torch.Tensor
    bias: torch.Tensor


def fit(training):
    z = support(training.tokens)
    y = training.hidden
    totals = len(y) * torch.tensor(REPORTS)
    matches = (totals + (z * y).sum(0)) // 2
    rates = tuple(
        Q(a + 1, b + 2) for a, b in zip(matches.tolist(), totals.tolist(), strict=True)
    )
    rho = Q(int(y.prod(1).sum()), len(y))
    x = positive(z)
    avg = x.mean(0)
    centered = x - avg
    target = y.to(DT)
    slope = torch.linalg.solve(
        centered.T @ centered + torch.eye(3, dtype=DT) / 10000,
        centered.T @ (target - target.mean(0)),
    )
    return Model(rates, rho, slope, target.mean(0) - avg @ slope)


def posterior(counts, rates, rho):
    odds = [(p / (1 - p)) ** count for p, count in zip(rates, counts, strict=True)]
    a, b, c = [(o - 1) / (o + 1) for o in odds]
    normalizer = 1 + rho * a * b * c
    return tuple(
        (x + rho * y * z) / normalizer for x, y, z in ((a, b, c), (b, c, a), (c, a, b))
    )


def read(counts, rates, rho):
    # Exact rational signs at each of the 32 possible count triples.
    # All-zero memory is the uninformative, ablated state.
    if not bool(counts.any()):
        return torch.zeros_like(counts, dtype=DT)
    z = counts.long()
    limits = torch.tensor(REPORTS)
    if not torch.equal(counts, z) or bool(
        ((z.abs() > limits) | ((z + limits) % 2 != 0)).any()
    ):
        raise ValueError("invalid evidence")
    levels = [range(-n, n + 1, 2) for n in REPORTS]
    table = torch.tensor(
        [[float(x) for x in posterior(row, rates, rho)] for row in product(*levels)],
        dtype=DT,
    )
    i, j, l = ((z + limits) // 2).T
    return table[(i * 4 + j) * 2 + l]


def predict(stack, idx, model, words):
    cache = protect(stack, words, idx)
    z = m.slots(cache, idx) / m.STEP
    blank = m.patch(cache, idx, torch.zeros_like(z))
    removed = m.slots(blank, idx) / m.STEP
    external = support(words)
    scores = {
        "internal": read(z, model.rates, model.rho),
        "independent": read(z, model.rates, Q(0)),
        "direct": read(external, model.rates, model.rho),
        "reversed": read(z, model.rates, -model.rho),
        "removed": read(removed, model.rates, model.rho),
        "ridge": positive(external) @ model.slope + model.bias,
    }
    return scores, {
        "counts": m.gap(z, external),
        "scores": m.gap(scores["internal"], scores["direct"]),
    }


def compare(selected, control, truth):
    a, b = selected == truth, control == truth
    ja, jb = a.all(1), b.all(1)
    return {
        "different": int((selected != control).sum()),
        "fix": int((a & ~b).sum()),
        "loss": int((b & ~a).sum()),
        "c_fix": int((a[:, 2] & ~b[:, 2]).sum()),
        "c_loss": int((b[:, 2] & ~a[:, 2]).sum()),
        "joint_fix": int((ja & ~jb).sum()),
        "joint_loss": int((jb & ~ja).sum()),
    }


def evaluate_trial(stack, idx, model, test, rho):
    scores, gap = predict(stack, idx, model, test.tokens)
    # Only the reference sees the actual test regime.
    scores["oracle"] = read(support(test.tokens), RATES, rho)
    pred = {key: m.classify(value) for key, value in scores.items()}
    return {
        "metrics": {key: m.metrics(value, test.hidden) for key, value in pred.items()},
        "versus": {
            key: compare(pred["internal"], value, test.hidden)
            for key, value in pred.items()
            if key != "internal"
        },
        "direct_error": gap,
    }


@torch.no_grad()
def audit(seed):
    stack = m.k.t.make(seed)
    training = generate(seed + 100, N, 16, Q(3, 4))
    idx = m.choose(stack, training.tokens)
    model = fit(training)
    results = {
        str(rho): evaluate_trial(
            stack, idx, model, generate(seed + offset, N, 24, rho), rho
        )
        for offset, rho in REGIMES[1:]
    }
    return {
        "seed": seed,
        "indices": idx.tolist(),
        "rates": [str(x) for x in model.rates],
        "rho": str(model.rho),
        "regimes": results,
    }


def combine(rows):
    metrics = {}
    for key in rows[0]["metrics"]:
        vals = [row["metrics"][key] for row in rows]
        metrics[key] = {
            "hits": sum(v["hits"] for v in vals),
            "joint": sum(v["joint"] for v in vals),
            "each": [sum(x) for x in zip(*(v["each"] for v in vals), strict=True)],
        }
    versus = {}
    for key in rows[0]["versus"]:
        vals = [row["versus"][key] for row in rows]
        out = {k: sum(v[k] for v in vals) for k in vals[0]}
        for stem in ("", "c_", "joint_"):
            net = [v[stem + "fix"] - v[stem + "loss"] for v in vals]
            out[stem + "min_leave_one"] = sum(net) - max(net)
        versus[key] = out
    errors = {
        key: max(v["direct_error"][key] for v in rows) for key in ("counts", "scores")
    }
    return {"metrics": metrics, "versus": versus, "direct_error": errors}


def evaluate():
    cases = [audit(seed) for seed in SEEDS]
    return {
        "tools_per_network": N,
        "lag": 12,
        "cases": cases,
        "summary": {
            rho: combine([row["regimes"][rho] for row in cases])
            for rho in cases[0]["regimes"]
        },
    }


if __name__ == "__main__":
    m.k.t.setup()
    print(
        json.dumps(evaluate(), sort_keys=True, separators=(",", ":"), allow_nan=False)
    )
