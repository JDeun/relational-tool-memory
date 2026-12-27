"""SILVERSIDE. Structural and distributional identification at fixed commands.

A deterministic noiseless column is a unit vector indexed by its response.
The independent error channel is the tensor power of [[7,1],[1,7]]/8.
Its inverse is the corresponding tensor power of [[7,-1],[-1,7]]/6.
Thus two noisy columns coincide exactly for identical noiseless responses.
The rational rank is the number of response classes. The full observation
law determines the total mass of each class, with no independence assumption
on the latent signs. A feature distribution is identified precisely when
that feature is constant on each class. Otherwise two point masses in one
class have identical observation laws but different feature distributions.

Independently, link L0 or L1 to device i for an H or N probe, respectively;
link the known positive reference to device i for an R probe. Responses
determine products of signs along paths. One can reverse all signs in any
component without the reference. Hence an individual sign requires a path
to the reference, a change requires a path between L0 and L1, and the full
state requires connectivity. With no reference, L0 and L1 are connected
exactly when some device receives both H and N. These are identification
claims for exact conditional laws, not certainty from a noisy sample.
"""

import json
from collections import Counter, defaultdict
from fractions import Fraction as Q
from itertools import product

NAMES = tuple(f"{op}{i}" for op in "HNR" for i in range(3))
STATES = tuple(product((1, -1), repeat=5))
FEATURES = ("past", "current", "change", "full")
REF = 5
EDGES = tuple((source, i + 2) for source in (0, 1, REF) for i in range(3))


def bits(mask):
    return tuple(i for i in range(len(NAMES)) if mask >> i & 1)


def commands(mask):
    return tuple(NAMES[i] for i in bits(mask))


def response(state):
    past, now, *devices = state
    return tuple(scale * d for scale in (past, now, 1) for d in devices)


def code(vector):
    return sum(1 << i for i, s in enumerate(vector) if s < 0)


def partition(labels):
    cells = defaultdict(list)
    for i, value in enumerate(labels):
        cells[value].append(i)
    return list(cells.values())


def constant(cells, values):
    return all(all(values[i] == values[c[0]] for i in c) for c in cells)


def graph(vertices, edges):
    """Component labels are independent of the response enumeration."""
    labels = list(range(vertices))
    for u, v in edges:
        a, b = labels[u], labels[v]
        labels = [a if x == b else x for x in labels]
    return labels


def inverse_check(k, correct=7, error=1):
    """Test exact inverse products by distance, for a binary symmetric channel.

    XOR shifts move the inverse row to zero. Permutations move a column of
    Hamming weight d to (1<<d)-1. Thus k+1 tests cover every entry.
    """
    if correct <= error or error < 0 or k < 0:
        raise ValueError("need a valid, informative channel")
    forward = [correct ** (k - d) * error**d for d in range(k + 1)]
    backward = [correct ** (k - d) * (-error) ** d for d in range(k + 1)]
    scale = (correct**2 - error**2) ** k
    if sum(forward[z.bit_count()] for z in range(1 << k)) != (correct + error) ** k:
        raise ArithmeticError("channel column sum")
    for d in range(k + 1):
        col = (1 << d) - 1
        value = sum(
            backward[z.bit_count()] * forward[(z ^ col).bit_count()]
            for z in range(1 << k)
        )
        if Q(value, scale) != int(d == 0):
            raise ArithmeticError("tensor inverse")
    return forward


def check(mask, observations, features, channels):
    selected = bits(mask)
    labels = [code([row[i] for i in selected]) for row in observations]
    classes = partition(labels)
    k = len(selected)
    likelihood = channels[k]
    # Enumerate the exact noisy column numerators, denominator 8^k.
    columns = [
        tuple(likelihood[(z ^ value).bit_count()] for z in range(1 << k))
        for value in labels
    ]
    if partition(columns) != classes:
        raise ArithmeticError("noisy column equivalence")
    group = graph(6, (EDGES[i] for i in selected))
    components = len(set(group))
    identifiable = {
        "past": group[0] == group[REF],
        "current": group[1] == group[REF],
        "change": group[0] == group[1],
        "full": components == 1,
    }
    # Arbitrary distributions over states. Appending the feature indicator
    # rows to the noiseless class matrix raises rank iff a class is split.
    distribution = {
        name: constant(classes, values) for name, values in features.items()
    }
    if distribution != identifiable:
        raise ArithmeticError("connectivity and distribution test disagree")
    if len(classes) != 2 ** (6 - components) or any(
        len(c) != 2 ** (components - 1) for c in classes
    ):
        raise ArithmeticError("class count versus free component signs")
    if mask < 64:
        overlap = bool((mask & 7) & (mask >> 3))
        if (
            any(identifiable[n] for n in ("past", "current", "full"))
            or overlap != identifiable["change"]
        ):
            raise ArithmeticError("unreferenced setting")
    return {
        "mask": mask,
        "rank": len(classes),
        "identified": identifiable,
        "classes": classes,
    }


def minima(masks):
    if not masks:
        return {"size": None, "sets": []}
    size = min(m.bit_count() for m in masks)
    return {"size": size, "sets": [commands(m) for m in masks if m.bit_count() == size]}


def summarize(rows):
    result = {}
    for name in FEATURES:
        masks = [r["mask"] for r in rows if r["identified"][name]]
        result[name] = {"count": len(masks), **minima(masks)}
    return result


def study():
    observations = [response(s) for s in STATES]
    features = {
        "past": [s[0] for s in STATES],
        "current": [s[1] for s in STATES],
        "change": [s[0] * s[1] for s in STATES],
        "full": STATES,
    }
    channels = [inverse_check(k) for k in range(10)]
    rows = [check(mask, observations, features, channels) for mask in range(512)]
    unreferenced = [r for r in rows if r["mask"] < 64]
    state = (1, -1, -1, 1, 1)
    opposite = tuple(-x for x in state)
    left, right = response(state), response(opposite)
    if left[:6] != right[:6] or any(
        a == b for a, b in zip(left[6:], right[6:], strict=True)
    ):
        raise ArithmeticError("global reversal")
    return {
        "command_order": NAMES,
        "state_order": ["L0", "L1", "D0", "D1", "D2"],
        "states": STATES,
        "subsets": rows,
        "minima": summarize(rows),
        "no_reference": summarize(unreferenced),
        "rank_counts": dict(Counter(r["rank"] for r in rows)),
        "inverse_verified_for_sizes": list(range(len(channels))),
        "reversal_witness": {
            "states": [state, opposite],
            "H_and_N": left[:6],
            "R": [left[6:], right[6:]],
            "change_sign": state[0] * state[1],
        },
        "proof": __doc__,
        "note": "Subset bit i selects command i. Classes contain zero-based indices in states. Identified flags hold for both noiseless state features and arbitrary latent-law feature distributions under the independent noisy channel. Change is L0*L1, with -1 indicating a switch. Minima are by cardinality.",
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, separators=(",", ":"), allow_nan=False))
