"""PRATINCOLE: predict a counterfactual policy's answer from repaired records.

An oracle may reveal pre-existing potential receipts in this coupling. No
historical receipt is reconstructed or replaced with a fresh independent draw.
"""

import json
from collections import Counter
from fractions import Fraction
from itertools import product

import rtm_repair_memodaydory_greenbul as g

SLOTS = tuple(product(g.KINDS, range(1, g.BUDGET + 1)))
CAPS = (0, 1, 2)


def mass(initial, known):
    """Integer weight with missing slots integrated out on a common scale."""
    for (kind, _), sign in known.items():
        initial = g.update(initial, kind, sign)
    return sum(initial) * 32 ** (len(SLOTS) - len(known))


def partition(initial, known, clean):
    """Marginalize the hidden clean path, counting shared reports only once."""
    votes = Counter()
    reads = Counter()
    for leaf in clean:
        evidence = leaf.responses
        if any(known[k] != evidence[k] for k in known.keys() & evidence.keys()):
            continue
        weight = mass(initial, known | evidence)
        votes[leaf.answer] += weight
        reads[len(evidence.keys() - known.keys())] += weight
    assert sum(votes.values()) == mass(initial, known)
    return votes, reads


def frontier(initial, observed, clean):
    """Maximize agreement, then minimize expected cost for each hard cap."""
    # A slot absent from the clean path might still inform a missing response
    # through the shared latent permutation. Include all nine slots as options.
    available = tuple(slot for slot in SLOTS if slot not in observed)
    results = {}

    def solve(extra, left):
        key = frozenset(extra.items()), left
        if key in results:
            return results[key]
        known = observed | extra
        votes, _ = partition(initial, known, clean)
        total = sum(votes.values())
        best = (max(votes.values()), 0)
        if left and best[0] < total:
            for slot in available:
                if slot in extra:
                    continue
                a, b = (solve({**extra, slot: x}, left - 1) for x in g.SIGNS)
                candidate = (a[0] + b[0], total + a[1] + b[1])
                if candidate[0] > best[0] or (
                    candidate[0] == best[0] and candidate[1] < best[1]
                ):
                    best = candidate
                if best == (total, total):
                    break  # An uncertain node needs at least one read to be exact.
        results[key] = best
        return best

    return tuple(solve({}, cap) for cap in CAPS)


def study():
    totals = Counter()
    replay = Counter()
    necessary = Counter()
    records = 0
    for ordinary in product(g.SIGNS, repeat=3):
        initial = (1,) * len(g.STATES)
        for kind, sign in enumerate(ordinary):
            initial = g.update(initial, kind, sign, ordinary=True)
        clean = g.paths(initial, False)
        grouped = set()
        for leaf in g.paths(initial, True):
            # With deterministic actions, each corrected transcript defines
            # one information set. Clean responses are never decision inputs.
            observed = leaf.responses
            transcript = tuple(observed.items())
            assert transcript not in grouped
            grouped.add(transcript)
            votes, reads = partition(initial, observed, clean)
            n = sum(votes.values())
            assert n == sum(leaf.actual_weights) * 32 ** (len(SLOTS) - len(observed))
            assert max(reads) <= CAPS[-1]  # Both policies share the first action.
            replay.update(reads)
            totals["mass"] += n
            totals["corrected"] += votes[leaf.corrected]
            totals["ambiguous"] += n * (len(votes) > 1)
            choices = frontier(initial, observed, clean)
            assert choices[-1][0] == n
            assert choices[0][0] == max(votes.values())
            requisite = next(cap for cap, (hits, _) in enumerate(choices) if hits == n)
            necessary[requisite] += n
            for cap, (hits, cost) in enumerate(choices):
                totals["hits", cap] += hits
                totals["cost", cap] += cost
        records += len(grouped)
    denominator = len(g.STATES) * 32 ** (3 + len(SLOTS))
    assert (
        totals["mass"] == sum(replay.values()) == sum(necessary.values()) == denominator
    )
    replay_cost = sum(k * n for k, n in replay.items())
    assert totals["cost", CAPS[-1]] <= replay_cost

    def distribution(counts):
        return {str(k): Fraction(counts[k], denominator) for k in CAPS}

    return {
        "records": records,
        "corrected_agreement": Fraction(totals["corrected"], denominator),
        "ambiguous_mass": Fraction(totals["ambiguous"], denominator),
        "minimum_exact_cap": max(necessary),
        "minimum_exact_cap_mass": distribution(necessary),
        "caps": [
            {
                "cap": k,
                "agreement": Fraction(totals["hits", k], denominator),
                "reads": Fraction(totals["cost", k], denominator),
            }
            for k in CAPS
        ],
        "replay_reads": Fraction(replay_cost, denominator),
        "replay_read_mass": distribution(replay),
        "nonexistent_receipts_recoverable": False,
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, separators=(",", ":"), default=str))
