"""ROCKLING. Learn whether a one-of-each wiring prior is appropriate.

All likelihoods, posterior odds, MAP comparisons and sign votes are integers
up to common factors. Floating point is used for Gaussian queries and for
reporting probabilities. An event updates only its own history posterior.
"""

import json
from fractions import Fraction
from itertools import permutations, product
from math import fsum, prod
from typing import NamedTuple

import rtm_repair_memodaydory_swordfish as sw
import torch

g, t, DT = sw.g, sw.t, sw.DT
BASE = tuple(2305001 + 10 * j for j in range(24))
SIZES = (12, 60)
ARMS = ("I", "J", "half", "mixture", "hard")
ROLES = tuple(product(range(9), repeat=3))
ASSIGNMENTS = frozenset(sw.LAYOUTS)
PRIOR = (4, 1, 1, 1, 1, 1, 1, 1, 1)
TYPES = ((0,), tuple(range(1, 5)), tuple(range(5, 9)))
ORDERS = tuple(permutations(range(3)))
CUBE = tuple(product((0, 1), repeat=3))
RATIO = 18  # 12**3 / 96


def prior(role):
    return prod(PRIOR[v] for v in role)


def audit(bases):
    rows = [{k: v + i for i, k in enumerate(("wire", "past", "test"))} for v in bases]
    flat = [v for row in rows for v in row.values()]
    if len(flat) != len(set(flat)) or not all(2305001 <= v <= 2305999 for v in flat):
        raise ValueError("seed collision or out of range")
    support = {
        r
        for r in ROLES
        if sorted(0 if k == 0 else 1 if k < 5 else -1 for k in r) == [-1, 0, 1]
    }
    if support != ASSIGNMENTS or len(support) != 96 or sum(map(prior, ROLES)) != 12**3:
        raise ArithmeticError("bad role support")
    for j in range(3):
        for k, p in enumerate(PRIOR):
            mass_i = sum(prior(r) for r in ROLES if r[j] == k)
            mass_j = sum(1 for r in ASSIGNMENTS if r[j] == k)
            if mass_i != RATIO * mass_j or mass_i != 144 * p:
                raise ArithmeticError("unmatched single-channel priors")
    return rows


def wire(seed, world):
    if world == "J":
        return g.wire(seed)
    if world != "I":
        raise ValueError("unknown generator")
    # Do not reject accidental one-of-each layouts.
    return (
        torch.randint(12, (3,), generator=torch.Generator().manual_seed(seed)) - 3
    ).clamp_min(0)


def draw(seed, n, roles, past):
    rng = torch.Generator().manual_seed(seed)

    def roll(k, *shape):
        return torch.randint(k, (n, 3, *shape), generator=rng)

    def signs(*shape):
        return 2 * roll(2, *shape) - 1

    sensors = signs(4)
    copy = (roll(16) < 11) & (roles != 0)
    target = torch.where(copy, (sensors * g.ROLES[roles].long()).sum(2), signs())
    truth = torch.cat((sensors, target[..., None]), 2)
    actions = signs(5)
    good = torch.tensor([7, 7, 7, 7, 7 if past else 5])
    rewards = torch.where(roll(8, 5) < good, 1, -1) * actions * truth
    log = g.Ledger(actions.to(torch.int8), rewards.to(torch.int8))
    if past:
        return log
    return log, torch.randn((n, 2, 3), dtype=DT, generator=rng), target


def evidence(log, past):
    """1024 P(B=t,V | U,r) per channel and role, t negative then positive."""
    z = log.observed().long()
    u, v = z[:, :, :4], z[:, :, 4:]
    chosen = u @ g.ROLES.long().T
    reliability = 3 if past else 1
    signs = torch.tensor([-1, 1])
    mass = (64 + 33 * chosen[..., None] * signs) * (
        4 + reliability * v[..., None] * signs
    )
    # Cross-check by integrating the source sign before the copy mixture.
    source = u[:, :, [0, 0, 1, 2, 3, 0, 1, 2, 3]]
    polarity = g.ROLES.sum(1).long()
    check = sum(
        (4 + 3 * source[..., None] * s)
        * (16 + 11 * polarity[:, None] * s * signs)
        * (4 + reliability * v[..., None] * signs)
        for s in (-1, 1)
    )
    if not torch.equal(2 * mass, check) or not torch.equal(
        mass.sum(-1), 512 + 66 * reliability * chosen * v
    ):
        raise ArithmeticError("likelihood mismatch")
    return mass


def group(row):
    return (row[0], sum(row[1:5]), sum(row[5:]))


def sums(a, b, c):
    def weighted(v):
        return 4 * v[0] + v[1] + v[2]

    independent = weighted(a) * weighted(b) * weighted(c)
    constrained = sum(a[i] * b[j] * c[k] for i, j, k in ORDERS)
    return independent, constrained


def best(items, score):
    return min(items, key=lambda p: (-score(p), p))


class Posterior(NamedTuple):
    i: int
    j: int
    maps: dict

    def probability(self):
        return Fraction(RATIO * self.j, self.i + RATIO * self.j)

    def report(self):
        p = float(self.probability())
        if not 0 < p < 1:
            raise ArithmeticError("event probability outside floating reporting range")
        return p


def posterior(weights):
    i, j = sums(*(group(row) for row in weights))
    if i <= 0 or j <= 0:
        raise ArithmeticError(
            "both noisy models must give the observation positive mass"
        )
    if i < 4 * j:
        raise ArithmeticError("I must retain every in-support J layout")

    def likelihood(p):
        return prod(row[k] for row, k in zip(weights, p, strict=True))

    def independent(p):
        return prior(p) * likelihood(p)

    def constrained(p):
        return likelihood(p) if p in ASSIGNMENTS else 0

    imap = tuple(
        best(range(9), lambda k, row=row: row[k] * PRIOR[k]) for row in weights
    )
    local = [[best(indices, row.__getitem__) for indices in TYPES] for row in weights]
    jmap = best(
        (tuple(local[r][v] for r, v in enumerate(order)) for order in ORDERS),
        constrained,
    )
    # All in-support assignments have identical I prior numerator 4.
    # Outside support, J has exactly zero mass. Only these two MAPs compete.
    candidates = (imap, jmap)
    maps = {
        "I": imap,
        "J": jmap,
        "half": best(candidates, lambda p: independent(p) * j + constrained(p) * i),
        "mixture": best(candidates, lambda p: independent(p) + RATIO * constrained(p)),
        "hard": jmap if RATIO * j > i else imap,
    }
    return Posterior(i, j, maps)


def crosscheck(weights, result):
    """Full 729-layout sum and MAP independent of the grouped calculation."""
    a = {}
    b = {}
    for role in ROLES:
        likelihood = weights[0][role[0]] * weights[1][role[1]] * weights[2][role[2]]
        a[role] = likelihood * 4 ** role.count(0)
        b[role] = likelihood if role in ASSIGNMENTS else 0
    i, j = sum(a.values()), sum(b.values())
    if (i, j) != (result.i, result.j):
        raise ArithmeticError("layout mass mismatch")
    scoring = {
        "I": a.__getitem__,
        "J": b.__getitem__,
        "half": lambda p: a[p] * j + b[p] * i,
        "mixture": lambda p: a[p] + 18 * b[p],
        "hard": (b if 18 * j > i else a).__getitem__,
    }
    for arm, score in scoring.items():
        if max(ROLES, key=score) != result.maps[arm]:
            raise ArithmeticError("layout MAP mismatch")


def fit(history):
    # 256+99*role_sensor*V per training observation, common denominator dropped.
    factors = (evidence(history, True).sum(-1) // 2).permute(1, 2, 0)
    weights = tuple(
        tuple(prod(values) for values in channel) for channel in factors.tolist()
    )
    result = posterior(weights)
    crosscheck(weights, result)
    return weights, result


class Event(NamedTuple):
    roles: Posterior
    masses: tuple


def update(weights, row, check=False):
    source = tuple(
        tuple(
            tuple(w * cell[b] for w, cell in zip(wire, channel, strict=True))
            for b in (0, 1)
        )
        for wire, channel in zip(weights, row, strict=True)
    )
    grouped = [[group(word) for word in channel] for channel in source]
    masses = tuple(
        sums(grouped[0][i], grouped[1][j], grouped[2][k]) for i, j, k in CUBE
    )
    combined = tuple(
        tuple(x + y for x, y in zip(minus, plus, strict=True)) for minus, plus in source
    )
    role = posterior(combined)
    if tuple(map(sum, zip(*masses, strict=True))) != (role.i, role.j):
        raise ArithmeticError("event normalization mismatch")
    if check:
        crosscheck(combined, role)
        for bits, pair in zip(CUBE, masses, strict=True):
            likelihood = [
                prod(source[j][bits[j]][p[j]] for j in range(3)) for p in ROLES
            ]
            ref_i = sum(w * prior(p) for p, w in zip(ROLES, likelihood, strict=True))
            ref_j = sum(
                w for p, w in zip(ROLES, likelihood, strict=True) if p in ASSIGNMENTS
            )
            if (ref_i, ref_j) != pair:
                raise ArithmeticError("joint sign mismatch")
    return Event(role, masses)


def vote(event, direction):
    # I and J use different normalizers. The fixed half mixture averages
    # normalized distributions. Bayesian averaging includes the model evidence.
    u = sum(v * m[0] for v, m in zip(direction, event.masses, strict=True))
    v = sum(v * m[1] for v, m in zip(direction, event.masses, strict=True))
    i, j = event.roles.i, event.roles.j
    return (u, v, u * j + v * i, u + RATIO * v, v if RATIO * j > i else u)


def answer(events, question):
    if question.shape != (len(events), 3):
        raise ValueError("expected one live question per event")
    directions = g.signed(question @ g.CUBE.T).tolist()
    return torch.tensor(
        [
            [1 if value >= 0 else -1 for value in vote(event, d)]
            for event, d in zip(events, directions, strict=True)
        ]
    )


def evaluate(model, record, questions, truth, actual):
    weights, history = model
    events = [
        update(weights, row, k == 0)
        for k, row in enumerate(evidence(record, False).tolist())
    ]
    first = answer(events, questions[:, 0])
    second = answer(events, questions[:, 1])
    # No test truth or actual layout is used before this scoring boundary.
    predictions = torch.stack((first, second), 2)
    targets = g.signed((truth[:, None] * questions).sum(2))
    actual = tuple(actual.tolist())
    return {
        "history_J": history.report(),
        "event_J": fsum(e.roles.report() for e in events) / len(events),
        "history_maps": history.maps,
        "history_all": {k: int(p == actual) for k, p in history.maps.items()},
        "event_all": {k: sum(e.roles.maps[k] == actual for e in events) for k in ARMS},
        "history_hard_J": int(RATIO * history.j > history.i),
        "event_hard_J": sum(RATIO * e.roles.j > e.roles.i for e in events),
        "arms": {
            arm: sw.grade(predictions[:, j], targets, predictions[:, 0])
            for j, arm in enumerate(ARMS)
        },
    }


def run(seeds, world):
    actual = wire(seeds["wire"], world)
    history = draw(seeds["past"], 60, actual, True)
    models = {n: fit(history.first(n)) for n in SIZES}
    record, questions, truth = draw(seeds["test"], 512, actual, False)
    return {
        "seeds": seeds,
        "world": world,
        "wire": actual.tolist(),
        "supports_J": int(tuple(actual.tolist()) in ASSIGNMENTS),
        "data": {
            n: evaluate(model, record, questions, truth, actual)
            for n, model in models.items()
        },
    }


def summarize(parts):
    scores = {}
    for arm in ARMS:
        values = {
            k: sum(r["arms"][arm][k] for r in parts) for k in parts[0]["arms"][arm]
        }
        for metric in ("first", "second", "individual", "pair"):
            gaps = [r["arms"][arm][metric] - r["arms"]["I"][metric] for r in parts]
            values[metric + "_gap"] = sum(gaps)
            values[metric + "_loo_min"] = sum(gaps) - max(gaps)
            values[metric + "_loo_max"] = sum(gaps) - min(gaps)
        scores[arm] = values
    return {
        "arms": scores,
        "history_J": fsum(p["history_J"] for p in parts) / len(parts),
        "event_J": fsum(p["event_J"] for p in parts) / len(parts),
        "history_all": {k: sum(p["history_all"][k] for p in parts) for k in ARMS},
        "event_all": {k: sum(p["event_all"][k] for p in parts) for k in ARMS},
        "history_hard_J": sum(p["history_hard_J"] for p in parts),
        "event_hard_J": sum(p["event_hard_J"] for p in parts),
    }


if __name__ == "__main__":
    plan = audit(BASE)
    t.setup()
    rows = [run(seeds, "J" if i < 12 else "I") for i, seeds in enumerate(plan)]
    total = {}
    for name in ("J", "I", "all"):
        subset = [r for r in rows if name == "all" or r["world"] == name]
        total[name] = {
            "environments": len(subset),
            "supports_J": sum(r["supports_J"] for r in subset),
            "data": {n: summarize([r["data"][n] for r in subset]) for n in SIZES},
        }
    print(
        json.dumps(
            {
                "rows": rows,
                "total": total,
                "support": "I assigns 2/9 mass to the 96 J layouts. Under equal model priors J has posterior probability at most 9/11 even if a supported wiring becomes known exactly. Layout MAP and model choice differ.",
                "note": "Both single-channel priors are 4/12 for no link and 1/12 for each signed sensor. J assigns zero to unsupported layouts. Every event updates a frozen history using only its own 15 observations. Hard model ties favor I and MAP ties favor lexicographic order. History and event J are mean posterior probabilities. All counts exact three-channel MAP recoveries. Fixed and lost without a prefix count pairs. Gaps and deletion ranges favor each arm over I. Histories share prefix and test events.",
                "checks": "Integer likelihood products and decision votes. Full 729-layout history check and one full event per history. Every event checks grouped evidence against the sum over all eight sign triples.",
            },
            sort_keys=True,
            allow_nan=False,
        )
    )
