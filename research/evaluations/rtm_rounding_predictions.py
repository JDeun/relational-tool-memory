"""R5769. Lock forecasts on a different operation before observing its answers."""

import hashlib
import json
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations, product

import numpy as np
import rtm_rounding_interventions as dev
from rtm_carry_online_budget_confirmation_source_frontier import store_results

REG = "c08ceaf88118aafef2f34d625096231b33a05866"
BASE = "f68917e3f19b39599e36fcc042b18cc6114efa1b83379b5b8d51dc433b298b62"
DEST = dev.DEST.with_name("rtm-autoresearch-5769-rounding-predictions.json")
ARMS = ("trust", "uniform-adaptive", "uniform-fixed", "90-2", "90-3", "99-3")
BUDGETS = (0, 3, 3, 2, 3, 3)
RATES = (F(1), F(1, 8), F(1, 8), F(9, 10), F(9, 10), F(99, 100))
SPEC = tuple(
    product(("", "-"), (10, 11, 12, 15, 94, 95, 109, 110), (125, 375, 500, 625, 875))
)
TARGETS = tuple(f"{s}{d}.{f}" for s, d, f in SPEC)
KEYS = (
    "run",
    "registration",
    "development",
    "arms",
    "targets",
    "fee",
    "rates",
    "budgets",
)


def locked(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError("JSON lock mismatch")
    meta = json.loads(path.read_bytes())
    raw = path.with_suffix(".npz")
    if hashlib.sha256(raw.read_bytes()).hexdigest() != meta["raw"]:
        raise ValueError("NPZ lock mismatch")
    with np.load(raw, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def equivalent(sign, integer, fraction):
    last = integer % 10
    group = last if last in (0, 5) else 2 - integer % 2
    portion = 2 if fraction < 500 else (5 if fraction == 500 else 8)
    return dev.INPUTS.index(f"{sign}{group}.{portion}")


def fixed_triple(bits):
    def rank(js):
        return -len(set(map(tuple, bits[:, js]))), js

    return min(combinations(range(bits.shape[1]), 3), key=rank)


def restrict(bits, records, prior):
    surviving = [
        i
        for i, weight in enumerate(prior)
        if weight and all(bits[i, j] == bit for j, bit in records.items())
    ]
    mass = sum(prior[i] for i in surviving)
    if not mass:
        raise ValueError("Incompatible observations")
    return tuple(p / mass if i in surviving else F(0) for i, p in enumerate(prior))


def planner(bits, probes):
    @lru_cache(None)
    def action(posterior, budget):
        alive = tuple(i for i, p in enumerate(posterior) if p)
        if len(alive) <= 1 or budget == 0:
            return -1
        weights = tuple(posterior[i] for i in alive)
        return dev.solve(bits[list(alive)], probes, weights)[budget][2]

    return action


def prior_for(arm, old):
    rate = RATES[arm]
    return tuple(rate if i == old else (1 - rate) / 7 for i in range(8))


def consult(bits, prior, plan, budget, fixed, ask):
    ledger = {}
    posterior = prior
    for step in range(budget):
        j = fixed[step] if fixed else plan(posterior, budget - step)
        if j < 0:
            break
        if j in ledger:
            raise ValueError("Repeated query")
        ledger[j] = ask(j)
        posterior = restrict(bits, ledger, prior)
    return ledger, posterior


def correction(bits, prior, ledger):
    j = next(reversed(ledger))
    before = ledger.copy()
    ledger[j] = 1 - before[j]
    wrong = restrict(bits, ledger, prior)
    ledger[j] = before[j]
    clean = restrict(bits, ledger, prior)
    assert ledger == before
    return wrong, clean


def report():
    base = locked(dev.DEST, BASE)
    bits = base["bits"]
    assert tuple(base["inputs"]) == dev.INPUTS and tuple(base["modes"]) == dev.MODES
    fixed = fixed_triple(bits)
    plan = planner(bits, tuple(map(int, base["probes"])))
    lookup = np.array([equivalent(*s) for s in SPEC])
    signatures = {tuple(row): i for i, row in enumerate(bits[:, base["fixed"]])}
    assert len(signatures) == 8
    pairs = np.array(list(product(range(8), repeat=2)))
    history = np.empty((64, 4), int)
    queries = np.full((64, 6, 3), -1)
    replies = queries.copy()
    posterior = np.empty((64, 6, 8))
    changed = np.empty((64, 8))
    corrected = np.empty_like(changed)

    def native(mode, j):
        return dev.observe(dev.MODES[mode], dev.INPUTS[j])[1]

    for row, (past, present) in enumerate(pairs):
        history[row] = [native(past, j) for j in base["fixed"]]
        old = signatures[tuple(history[row])]
        for arm, budget in enumerate(BUDGETS):
            prior = prior_for(arm, old)
            ledger, p = consult(
                bits,
                prior,
                plan,
                budget,
                fixed if arm == 2 else (),
                lambda j, m=present: native(m, j),
            )
            n = len(ledger)
            queries[row, arm, :n] = list(ledger)
            replies[row, arm, :n] = list(ledger.values())
            posterior[row, arm] = p
            if arm == 1:
                assert n == 3
                changed[row], corrected[row] = correction(bits, prior, ledger)
    forecast = posterior @ bits[:, lookup]
    corrupted = changed @ bits[:, lookup]
    restored = corrected @ bits[:, lookup]
    calls = (queries >= 0).sum(axis=(0, 2)).tolist()
    return {
        "run": 5769,
        "registration": REG,
        "development": BASE,
        "arms": ARMS,
        "targets": TARGETS,
        "fee": float(dev.FEE),
        "rates": list(map(str, RATES)),
        "budgets": BUDGETS,
        "fixedTriple": fixed,
        "historyCalls": history.size,
        "currentCalls": calls,
        "targetCalls": 0,
        "tieBreak": "cause argmax uses first index in R5768 order",
        "axes": "pairs=old by current; history=dev fixed order; queries / replies=pair,arm,step (-1 padding); posterior=pair,arm,cause; forecast=pair,arm,target; corrupted / restored=pair,target",
    }, {
        "pairs": pairs,
        "history": history,
        "queries": queries,
        "replies": replies,
        "posterior": posterior,
        "lookup": lookup,
        "forecast": forecast,
        "corrupted": corrupted,
        "restored": restored,
        "corruptedPosterior": changed,
        "restoredPosterior": corrected,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    store_results(*report(), DEST, KEYS)
