"""CATFISH. Exact post-history storage for at most one delayed bit correction."""

import json
from fractions import Fraction as Q
from itertools import combinations, product
from math import comb, prod

SIGNS = (-1, 1)
DEFER = Q(3, 4)


def bits(size):
    if size < 1:
        raise ValueError("empty alphabet")
    return (size - 1).bit_length()


def posterior(xs):
    # Uniform prior and common likelihood denominators cancel. Compute both
    # hidden-sign likelihoods separately, including after each individual edit.
    a, b = (prod(3 if z == h else 1 for z in xs) for h in SIGNS)
    return Q(b, a + b)


def decide(p):
    if max(p, 1 - p) <= DEFER:
        return 0
    return 1 if p > 1 - p else -1


def flip(xs, i):
    return (*xs[:i], -xs[i], *xs[i + 1 :])


def count_prediction(n, k, exact):
    if not 0 <= k <= n:
        raise ValueError("invalid positive count")
    if exact:
        return Q(3**k, 3**k + 3 ** (n - k))
    return int(2 * k > n) - int(2 * k < n)


def theory(n):
    """State counts after n reports. No prefix-update or repeated-edit claim."""
    if n < 2 or n % 2:
        raise ValueError("positive even length required")
    m = n // 2
    outer = 2 * int(m >= 2)
    return {
        "none_decision": 3,
        "none_posterior": n + 1,
        "index_decision": comb(n, m) + 2 * comb(n, m - 1) + outer,
        "index_posterior": 2**n,
        "supplied_decision": 3 + outer,
        "supplied_posterior": n + 1,
    }


def supplied_code(n, k, exact):
    # An old positive report decreases k by one. Its position gives no further
    # information needed for the update, but it IS allowed in the lower bound.
    return k if exact else max(-2, min(2, k - n // 2))


def supplied_read(n, code, old, exact):
    if old not in (-1, 0, 1):
        raise ValueError("invalid side information")
    # Zero denotes the no-edit request. Callers never ask about an unavailable
    # sign, e.g. an old negative in the all-positive history.
    if exact:
        return count_prediction(n, code - old, True)
    return int(code > old) - int(code < old)


def conflict(x, y):
    """An edit question has to be legal on BOTH histories to separate them."""
    a, out = x
    b, other = y
    if out[0] != other[0]:
        return True
    return any(
        u == v and out[j + 1] != other[j + 1]
        for j, (u, v) in enumerate(zip(a, b, strict=True))
    )


def clique(representatives):
    # Each pair must require different decoder outputs on a common legal query.
    # This matches the constructive upper bound without assigning meaning to
    # nonexistent old signs or assuming a position-independent decoder.
    values = list(representatives.values())
    if not all(conflict(a, b) for a, b in combinations(values, 2)):
        raise ArithmeticError("incompatible-state lower bound not established")
    return len(values)


def enumerate_states(n):
    if n < 2 or n % 2:
        raise ValueError("positive even length required")
    signatures = {k: set() for k in theory(n) if not k.startswith("supplied")}
    reps = {key: {} for key in ("supplied_decision", "supplied_posterior")}
    balanced = {key: set() for key in theory(n)}
    count = queries = 0
    for xs in product(SIGNS, repeat=n):
        count += 1
        k = xs.count(1)
        # Include the answer before the edit as well as n separate edits of
        # the initial record. None of the edits are chained.
        probabilities = (posterior(xs), *(posterior(flip(xs, i)) for i in range(n)))
        decisions = tuple(map(decide, probabilities))
        queries += len(probabilities)
        for exact, suffix, out in (
            (False, "decision", decisions),
            (True, "posterior", probabilities),
        ):
            plain = "none_" + suffix
            index = "index_" + suffix
            supplied = "supplied_" + suffix
            signatures[plain].add(out[0])
            signatures[index].add(out)
            code = supplied_code(n, k, exact)
            reps[supplied].setdefault(code, (xs, out))
            for old, want in zip((0, *xs), out, strict=True):
                if supplied_read(n, code, old, exact) != want:
                    raise ArithmeticError("side-information decoder mismatch")
                if count_prediction(n, k - old, exact) != want:
                    raise ArithmeticError("count replay mismatch")
            if k == n // 2:
                balanced[plain].add(out[0])
                balanced[index].add(out)
                balanced[supplied].add(code)
    actual = {key: len(values) for key, values in signatures.items()}
    lower = {key: clique(values) for key, values in reps.items()}
    actual.update(lower)
    if actual != theory(n) or count != 2**n:
        raise ArithmeticError("state count mismatch")
    middle = {key: len(values) for key, values in balanced.items()}
    if any(
        amount != (comb(n, n // 2) if key.startswith("index") else 1)
        for key, amount in middle.items()
    ):
        raise ArithmeticError("balanced witness mismatch")
    return actual, middle, lower, queries


def audit(n):
    actual, middle, lower, queries = enumerate_states(n)
    sizes = {key: bits(v) for key, v in actual.items()}
    # Raw histories can be rescanned. When a separate reader retains a copy
    # and only sends an old sign on demand, count its n bits as well.
    return {
        "n": n,
        "histories": 2**n,
        "current_and_edit_queries": queries,
        "states": actual,
        "formula": theory(n),
        "bits": sizes,
        "balanced_states": middle,
        "balanced_bits": {k: bits(v) for k, v in middle.items()},
        "supplied_clique": lower,
        "storage": {
            "raw_rescan": n,
            "separate_raw": n,
            "raw_plus_supplied_decision": n + sizes["supplied_decision"],
            "raw_plus_supplied_posterior": n + sizes["supplied_posterior"],
        },
        "edit_message": {"index_bits": bits(n), "additional_old_sign_bits": 1},
    }


def study():
    rows = [audit(n) for n in range(2, 13, 2)]
    return {
        "cases": rows,
        "histories": sum(v["histories"] for v in rows),
        "current_and_edit_queries": sum(v["current_and_edit_queries"] for v in rows),
        "fixed_length_after_history": True,
        "max_edits": 1,
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, separators=(",", ":"), allow_nan=False))
