"""Verify four case-change reports without invoking the simulator or policy."""

from math import fsum, log2
from random import Random

_NAMES = ("noise", "local", "shared")
_DRAWS = {"linked": (0, 1, 2, 2), "noisy": (0, 0, 1, 2)}


def _require(condition, detail):
    if not condition:
        raise ValueError(detail)


def _same(record, expected, field):
    """Validate JSON shape and numeric values, rejecting bool-as-int matches."""
    if isinstance(expected, dict):
        _require(type(record) is dict and record.keys() == expected.keys(), field)
        for key, value in expected.items():
            _same(record[key], value, f"{field}.{key}")
    elif isinstance(expected, list):
        _require(type(record) is list and len(record) == len(expected), field)
        for item, value in zip(record, expected, strict=True):
            _same(item, value, field)
    elif isinstance(expected, float):
        _require(type(record) in (float, int) and record == expected, field)
    else:
        _require(type(record) is type(expected) and record == expected, field)


def _entropy_key(scenarios, prior, tool):
    """Rank by binary entropy, resolving rounded entropy ties with branch mass."""
    totals = [
        fsum(w for w, row in zip(prior, scenarios, strict=True) if row[tool] == bit)
        for bit in range(2)
    ]
    small = min(totals)
    p = small / fsum(prior)
    h = -fsum(t * log2(t) for t in (p, 1.0 - p) if t > 0)
    return h, small


def check(seed, family, budget, history, events):
    """Reconstruct each true state and each potentially mistaken inferred state."""
    _require(type(seed) is int and family in _DRAWS, "seed or family")
    _require(type(budget) is int and budget in (1, 2), "budget")
    _require(type(events) is list and len(events) == 4, "expected four reports")
    gen = Random(seed)
    labels = [0, 1, 2, 3] * 2
    gen.shuffle(labels)
    truth = [gen.randrange(2) for _ in labels]
    initial = [
        [int(i == label) for i in range(4)] + [bit]
        for label, bit in zip(labels, truth, strict=True)
    ]
    _same(history, initial, "history")
    schedule = list(range(4))
    gen.shuffle(schedule)
    prior = [1, 1, 1]
    belief = truth.copy()
    results = []
    for wave, label in enumerate(schedule):
        pair = [i for i in range(8) if labels[i] == label]
        anchor = pair[gen.randrange(2)]
        peer = sum(pair) - anchor
        mode = _DRAWS[family][gen.randrange(4)]
        reported = 1 - truth[anchor]
        truth[anchor] ^= int(mode != 0)
        truth[peer] ^= int(mode == 2)

        # A probe of either member uses the matching upper-case extension.
        # Its result is exactly that member's current case bit.
        local = belief.copy()
        local[anchor] = reported
        shared = local.copy()
        shared[peer] ^= 1
        scenarios = [belief, local, shared]
        first = _entropy_key(scenarios, prior, anchor)
        second = _entropy_key(scenarios, prior, peer)
        order = [anchor, peer] if first >= second else [peer, anchor]
        remaining = list(range(3))
        calls = []
        for tool in order:
            if len(calls) == budget or len(remaining) == 1:
                break
            bit = truth[tool]
            calls.append([tool, bit])
            remaining = [i for i in remaining if scenarios[i][tool] == bit]
        _require(mode in remaining, "true mode eliminated")
        total = fsum(prior[i] for i in remaining)
        posterior = [w / total if i in remaining else 0.0 for i, w in enumerate(prior)]
        winner = posterior.index(max(posterior))
        if budget == 2:
            _require(
                remaining == [mode] and winner == mode, "ambiguous two-check result"
            )
        belief = scenarios[winner]
        expected = {
            "anchor": anchor,
            "reported": reported,
            "observation": {
                "peer": peer,
                "prior": prior,
                "calls": calls,
                "posterior": posterior,
                "choice": _NAMES[winner],
                "belief": belief,
            },
        }
        _same(events[wave], expected, f"wave {wave}")
        results.append(
            {
                "anchor": anchor,
                "peer": peer,
                "mode": _NAMES[mode],
                "truth": truth.copy(),
                "calls": len(calls),
                "matched": winner == mode,
            }
        )
        prior = [prior[i] + posterior[i] for i in range(3)]
    return results
