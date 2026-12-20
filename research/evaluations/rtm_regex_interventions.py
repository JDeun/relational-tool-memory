"""R5781. Group anonymous native regex environments, then plan active probes."""

import re

import numpy as np
import rtm_rounding_objective as planner
from rtm_carry_online_budget_confirmation_source_frontier import store_results

REG = "d04a12c1f18ee5e531b0354642ba02a00941efd3"
DEST = planner.DEST.with_name("rtm-autoresearch-5781-regex-discovery.json")
KEYS = ("run", "registration", "rates", "fee", "budget")


def options(code):
    return (
        (re.IGNORECASE if code & 1 else 0)
        | (re.MULTILINE if code & 2 else 0)
        | (re.DOTALL if code & 4 else 0)
    )


def probe(column, live=False):
    condition = column + 1
    if condition not in range(1, 8):
        raise ValueError("Unknown probe")
    anchor = "Orchid" if live else "Lilac"
    pattern = "^" + anchor + ".Z$"
    word = anchor.lower() if condition & 1 else anchor
    prefix = ("previous\n" if live else "lead\n") if condition & 2 else ""
    middle = "\n" if condition & 4 else ("?" if live else "!")
    return pattern, prefix + word + middle + "Z"


def observe(code, j, live):
    pattern, text = probe(j, live)
    return int(re.search(pattern, text, flags=options(code)) is not None)


def discover(dev):
    # No class count, identifiers, flags or response semantics enter clustering.
    if dev.ndim != 2 or not np.isin(dev, (0, 1)).all():
        raise ValueError("Expected binary responses")
    groups, labels = np.unique(dev, axis=0, return_inverse=True)
    return groups, labels.reshape(-1)


def update(table, w, ledger):
    active = np.ones(len(w), bool)
    for j, reply in ledger.items():
        active &= table[:, j] == reply
    if not active.any():
        raise ValueError("Contradictory evidence")
    mass = np.where(active, w, 0)
    return mass / mass.sum()


def consult(table, weights, choose, ask):
    ledger = {}
    support = tuple(range(len(table)))
    for step in range(3):
        j = choose(support, 3 - step)[2]
        if j < 0:
            break
        if j in ledger:
            raise ValueError("Duplicate test")
        reply = ask(j)
        ledger[j] = reply
        support = tuple(i for i in support if table[i, j] == reply)
        if not support:
            raise ValueError("New response did not transfer")
    p = update(table, weights, ledger)
    if not ledger:
        return ledger, p, p.copy(), p.copy()
    j = next(reversed(ledger))
    ledger[j] ^= 1
    broken = update(table, weights, ledger)
    ledger[j] ^= 1
    restored = update(table, weights, ledger)
    return ledger, p, broken, restored


def report():
    rng = np.random.default_rng(578101)
    fixtures = rng.permutation(np.tile(np.arange(8), 3))
    dev = np.array(
        [[observe(code, j, False) for j in range(7)] for code in fixtures], np.uint8
    )
    signatures, labels = discover(dev)
    assert len(signatures) == 8
    lookup = {tuple(row[:4]): i for i, row in enumerate(signatures)}
    assert len(lookup) == len(signatures)
    # The environment harness alone knows which native flags serve each cluster.
    modes = np.array([fixtures[np.flatnonzero(labels == i)[0]] for i in range(8)])
    assert len(np.unique(modes)) == 8
    old = np.array(
        [[observe(code, j, True) for j in range(4)] for code in modes], np.uint8
    )
    shape = (3, 8, 8)
    queries = np.full((*shape, 3), -1)
    replies = queries.copy()
    posterior = np.empty((*shape, 8))
    bad = np.empty_like(posterior)
    restored = np.empty_like(posterior)
    weights = np.empty((3, 8, 8))
    for a, r in enumerate(planner.RATES):
        for past, bits in enumerate(old):
            idx = lookup[tuple(bits)]
            odds = int(7 * r / (1 - r))
            counts = tuple(odds if i == idx else 1 for i in range(8))
            choose = planner.policy(
                signatures.astype(int), signatures.astype(int), counts, "target"
            )
            weights[a, past] = np.asarray(counts) / sum(counts)
            for present, code in enumerate(modes):
                key = (a, past, present)
                ledger, posterior[key], bad[key], restored[key] = consult(
                    signatures, counts, choose, lambda j, c=code: observe(c, j, True)
                )
                n = len(ledger)
                queries[key][:n] = list(ledger)
                replies[key][:n] = list(ledger.values())
    forecast = posterior @ signatures
    corrupted = bad @ signatures
    corrected = restored @ signatures
    counts = (queries >= 0).sum(-1)
    changes = (np.abs(corrupted - forecast) > 1e-8).any(-1)
    error = max(
        float(np.abs(corrected - forecast).max()),
        float(np.abs(restored - posterior).max()),
    )
    return (
        {
            "run": 5781,
            "registration": REG,
            "rates": list(map(float, planner.RATES)),
            "fee": 0.02,
            "budget": 3,
            "clusters": len(signatures),
            "developmentCalls": int(dev.size),
            "historyCalls": int(old.size),
            "activeCalls": counts.sum(axis=(1, 2)).tolist(),
            "targetCalls": 0,
            "stops": (counts == 0).sum(axis=(1, 2)).tolist(),
            "changed": changes.sum(axis=(1, 2)).tolist(),
            "maxDelta": error,
            "restored": bool(error <= 1e-8 and np.array_equal(changes, counts > 0)),
            "axes": "queries / replies=policy,old,current,step; posterior=policy,old,current,cluster; forecast=policy,old,current,column; fixtures and modes=environment metadata only",
        },
        {
            "dev": dev,
            "signatures": signatures,
            "labels": labels,
            "weights": weights,
            "queries": queries,
            "replies": replies,
            "posterior": posterior,
            "forecast": forecast,
            "fixtures": fixtures,
            "modes": modes,
            "old": old,
            "badPosterior": bad,
            "restoredPosterior": restored,
            "corrupted": corrupted,
            "corrected": corrected,
            "developmentInputs": [probe(i) for i in range(7)],
            "probeInputs": [probe(i, True) for i in range(7)],
        },
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    store_results(*report(), DEST, KEYS)
