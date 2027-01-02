"""BARNACLE. Exact state for re-pairing signed observations.

Positions are fixed and the identity pairing is the reference order. A full
query supplies the B index for each A position. An independent Moore-machine
check instead uses consecutive swaps of neighboring B entries.
"""

import json
from collections import Counter
from itertools import permutations, product
from math import comb, factorial

N = 6


def total(row):
    n = len(row) // 2
    return sum(u * v for u, v in zip(row[:n], row[n:], strict=True))


def swap(row, j):
    n = len(row) // 2
    if not 0 <= j < n - 1:
        raise ValueError("expected two adjacent B positions")
    i = n + j
    return row[:i] + (row[i + 1], row[i]) + row[i + 2 :]


def replace(row, j, sign):
    if not 0 <= j < len(row) or sign not in (-1, 1):
        raise ValueError("invalid replacement")
    return row[:j] + (sign,) + row[j + 1 :]


def inverse(row):
    """The difference of the two commanded sums reveals the opposite sign."""
    n = len(row) // 2
    partners = []
    for i in range(2 * n):
        diff = total(replace(row, i, 1)) - total(replace(row, i, -1))
        if abs(diff) != 2:
            raise ArithmeticError("lost partner")
        partners.append(diff // 2)
    return tuple(partners[n:] + partners[:n])


def labels(keys):
    ids = {}
    return tuple(ids.setdefault(key, len(ids)) for key in keys)


def exhaustive(rows, n):
    """Hamming distances encode sums bijectively via S=n-2d."""
    orders = tuple(permutations(range(n)))
    columns = tuple(product((-1, 1), repeat=n))
    masks = {col: sum((v > 0) << i for i, v in enumerate(col)) for col in columns}
    permuted = {
        col: tuple(masks[tuple(col[i] for i in p)] for p in orders) for col in columns
    }

    def signature(row):
        left = masks[row[:n]]
        distances = bytes((left ^ right).bit_count() for right in permuted[row[n:]])
        if n - 2 * distances[0] != total(row):
            raise ArithmeticError("reference order mismatch")
        return distances

    return labels(signature(row) for row in rows), len(orders)


def structural(row):
    """Constant columns collapse by sum. Otherwise fix the global sign."""
    n = len(row) // 2
    if abs(sum(row[:n])) == n or abs(sum(row[n:])) == n:
        return ("constant", total(row))
    return tuple(v * row[0] for v in row)


def refine(rows, allow_replacement):
    """Independent sign-tuple transitions, with no permutation lookup tables."""
    n = len(rows[0]) // 2
    index = {row: j for j, row in enumerate(rows)}
    edges = []
    for row in rows:
        targets = [index[swap(row, j)] for j in range(n - 1)]
        if allow_replacement:
            targets.extend(
                index[replace(row, j, t)] for j in range(2 * n) for t in (-1, 1)
            )
        edges.append(targets)
    classes = labels(total(row) for row in rows)
    depth = [len(set(classes))]
    while True:
        update = labels(
            (classes[j], tuple(classes[k] for k in targets))
            for j, targets in enumerate(edges)
        )
        if update == classes:
            return classes, depth
        classes = update
        depth.append(len(set(classes)))


def formula(n):
    # (A,B) and (-A,-B) are the only two nonconstant representatives.
    nonconstant = ((2**n - 2) ** 2) // 2
    counts = Counter()
    if nonconstant:
        counts[2] = nonconstant
    for j in range(n + 1):
        # Either column can be constant. Double constants overlap at +/-n.
        counts[4 * comb(n, j) - 2 * int(j in (0, n))] += 1
    return nonconstant + n + 1, counts


def witness(rows, same_a):
    """Both histories even agree in each column's marginal counts."""
    n = len(rows[0]) // 2
    seen = {}
    for row in rows:
        a, b = row[:n], row[n:]
        if abs(sum(a)) == n or abs(sum(b)) == n:
            continue
        detail = a if same_a else tuple(u * v for u, v in zip(a, b, strict=True))
        key = (total(row), sum(a), sum(b), detail)
        after = total(swap(row, 0))
        if key in seen and seen[key][1] != after:
            old, old_after = seen[key]
            return {
                "initial": total(row),
                "swap_B": [0, 1],
                "histories": [
                    {"A": old[:n], "B": old[n:], "after": old_after},
                    {"A": a, "B": b, "after": after},
                ],
            }
        seen[key] = (row, after)
    raise ArithmeticError("no witness")


def capacity(count):
    return {"states": count, "bits": (count - 1).bit_length()}


def analyze(n):
    if not 3 <= n <= N:
        raise ValueError("supported witness sizes are 3 through 6")
    rows = tuple(product((-1, 1), repeat=2 * n))
    canonical = labels(structural(r) for r in rows)
    exhaustive_ids, orders = exhaustive(rows, n)
    swap_ids, depth = refine(rows, False)
    replaced, full_depth = refine(rows, True)
    expected, histogram = formula(n)
    if not (orders == factorial(n) and canonical == exhaustive_ids == swap_ids):
        raise ArithmeticError("partition mismatch")
    if (
        len(set(canonical)) != expected
        or Counter(Counter(canonical).values()) != histogram
    ):
        raise ArithmeticError("class size mismatch")
    if len(set(replaced)) != len(rows) or any(inverse(row) != row for row in rows):
        raise ArithmeticError("incomplete replacement recovery")
    return {
        "pairs": n,
        "histories": len(rows),
        "orders": orders,
        "queries": len(rows) * orders,
        "present": capacity(depth[0]),
        "permutation": capacity(expected),
        "class_size_to_count": {str(k): v for k, v in histogram.items()},
        "swap_depth": depth,
        "with_replacement": capacity(full_depth[-1]),
        "combined_depth": full_depth,
        "same_A": witness(rows, True),
        "same_products": witness(rows, False),
        "accounting": {
            "signed_observations_bits": 2 * n,
            "binary_action_hit_pairs_bits": 4 * n,
            "additional_action_bits_given_all_signs": 2 * n,
            "current_permutation": capacity(orders),
            "naive_permutation_bits": n * (n - 1).bit_length(),
            "explicit_id_fields": 2 * n,
            "scope": "Queries use known slots. An absolute order supplied with a query needs no saved mapping. Retaining the mapping itself costs the current_permutation entry. With one fixed-width ID per observation multiply the field count by the ID width. No width is assumed.",
            "raw_records": "For arbitrary binary actions and hits, a signed product plus its action recovers the hit. The extra action budget assumes the uncompressed individual signs are retained. Mapping and ID costs are separate from the signed-history minimum.",
        },
        "proof": {
            "permutation": "Swapping two B entries at A positions i,j changes the sum by (A_i-A_j)(B_l-B_k) for B indices k,l in that order. Every such combination occurs. All differences vanish exactly when at least one column is constant. Otherwise nonzero differences identify both equality partitions and their signs fix relative orientation. A simultaneous global reversal is invisible.",
            "constant": "If at least one column is constant, every order gives the same sum and each of n+1 sums is attainable. The remaining (2^n-2)^2 histories form pairs under global reversal. A class index suffices because any next permitted command has the same output and successor class for every representative.",
            "replacement": "At any position, the difference of the sums after replacing by +1 and -1 is twice its partner. Thus two histories sharing a state must agree in both columns. Retaining those signs suffices.",
            "depth": "Depth zero separates only the current sums. Each refinement permits one more adjacent swap, or also one sign replacement in the combined check. Adjacent swaps generate every permutation. State counts use deterministic, exact, fixed-length storage.",
        },
    }


if __name__ == "__main__":
    print(
        json.dumps(analyze(N), sort_keys=True, allow_nan=False, separators=(",", ":"))
    )
