"""SAIGA. Exact observable laws under independent and event-wide copying."""

import json
from fractions import Fraction as Q
from itertools import combinations, product
from math import comb, prod

NAMES = "XYZW"
MODES = ("weak", "per_request", "per_event")
H = Q(48, 77)


def moment(r, b, h, mode, first, later):
    """Expected product for a subset with first-indicator and later-count.

    All reports share the candidate error. With independent copy coins, m
    copied references raise F1 to power first + m, so only its parity survives.
    """
    r, b, h = map(Q, (r, b, h))
    if not (-1 <= r <= 1 and 0 <= b <= 1 and 0 <= h <= 1):
        raise ValueError("invalid means or copying rate")
    if first not in (0, 1) or later < 0:
        raise ValueError("invalid subset")
    n = first + later
    if mode == "weak":
        reference = b**n
    elif mode == "per_event":
        reference = h * b ** (n % 2) + (1 - h) * b**n
    elif mode == "per_request":
        reference = sum(
            comb(later, m)
            * h**m
            * (1 - h) ** (later - m)
            * b ** (later - m + (first + m) % 2)
            for m in range(later + 1)
        )
    else:
        raise ValueError("unknown copy law")
    return r ** (n % 2) * reference


def monomial(signs, indices):
    return prod(signs[i] for i in indices)


def distribution(n, r, b, h, mode):
    """Invert moments by expanding the indicator product prod((1+x_i X_i)/2)."""
    if n not in range(1, 5):
        raise ValueError("one to four reports required")
    values = {}
    for size in range(n + 1):
        for indices in combinations(range(n), size):
            first = int(0 in indices)
            values[indices] = moment(r, b, h, mode, first, size - first)
    support = tuple(product((-1, 1), repeat=n))
    probability = tuple(
        sum(mu * monomial(x, idx) for idx, mu in values.items()) / 2**n for x in support
    )
    if min(probability) < 0 or sum(probability) != 1:
        raise ArithmeticError("invalid probability law")
    moments = {}
    for indices, value in values.items():
        recovered = sum(
            p * monomial(x, indices) for x, p in zip(support, probability, strict=True)
        )
        if recovered != value:
            raise ArithmeticError("moment inversion failed")
        if indices:
            moments["".join(NAMES[j] for j in indices)] = value
    return {"probabilities": probability, "moments": moments}


def parameters(sign, mode):
    if mode == "weak":
        return sign * Q(5, 16), Q(13, 16), Q(0)
    return sign * Q(13, 16), Q(5, 16), H


def compare(n, sign):
    laws = {k: distribution(n, *parameters(sign, k), k) for k in MODES}
    shared = {}
    different = {}
    for name in laws["weak"]["moments"]:
        rows = {k: v["moments"][name] for k, v in laws.items()}
        if len(set(rows.values())) == 1:
            shared[name] = rows["weak"]
        else:
            different[name] = rows
    vectors = {k: v["probabilities"] for k, v in laws.items()}
    tv = {}
    for left, right in combinations(MODES, 2):
        tv[left + "_vs_" + right] = (
            sum(abs(p - q) for p, q in zip(vectors[left], vectors[right], strict=True))
            / 2
        )
    return {
        "laws": vectors,
        "classes": len(set(vectors.values())),
        "shared": shared,
        "different": different,
        "total_variation": tv,
    }


def diagnostic(moments):
    """Within the six declared environments, three contrasts suffice.

    EX determines the sign because b is positive. At three reports,
    E[XY]-E[YZ] = h(1-h)(1-b^2) only with independent copy coins.
    For the other two laws, E[XYZW]-E[XY]^2 = h(1-h)(1-b^2)^2
    under event-wide copying, and zero with independent references.
    """
    mean = moments["X"]
    second = moments["XY"]
    pair_gap = second - moments["YZ"]
    fourth_gap = moments["XYZW"] - second**2
    if mean == 0 or second <= 0:
        raise ValueError("outside the declared family")
    mode = (
        "per_request" if pair_gap != 0 else "per_event" if fourth_gap != 0 else "weak"
    )
    return {
        "sign": 1 if mean > 0 else -1,
        "mode": mode,
        "mean": mean,
        "second": second,
        "pair_gap": pair_gap,
        "fourth_gap": fourth_gap,
    }


def evaluate():
    rows = {}
    for sign in (-1, 1):
        steps = {str(n): compare(n, sign) for n in range(1, 5)}
        diagnostic_rows = {}
        for mode in MODES:
            final = steps["4"]
            moments = final["shared"] | {
                k: v[mode] for k, v in final["different"].items()
            }
            found = diagnostic(moments)
            if (found["sign"], found["mode"]) != (sign, mode):
                raise ArithmeticError("failed moment identification")
            diagnostic_rows[mode] = found
            for n in range(2, 5):
                full = steps[str(n)]["laws"][mode]
                prefix = tuple(full[i] + full[i + 1] for i in range(0, len(full), 2))
                if prefix != steps[str(n - 1)]["laws"][mode]:
                    raise ArithmeticError("prefix marginal failed")
        earliest = {
            mode: next(
                (
                    n
                    for n in range(1, 5)
                    if steps[str(n)]["laws"][mode] != steps[str(n)]["laws"]["weak"]
                ),
                None,
            )
            for mode in MODES[1:]
        }
        rows[str(sign)] = {
            "steps": steps,
            "diagnostics": diagnostic_rows,
            "first_difference_from_weak": earliest,
        }
    return {
        "order": {str(n): list(product((-1, 1), repeat=n)) for n in range(1, 5)},
        "copy": H,
        "conditional_weights": {
            "weak": Q(1, 2),
            "per_request": Q(1, 4),
            "per_event": Q(1, 4),
        },
        "signs": rows,
    }


if __name__ == "__main__":
    print(json.dumps(evaluate(), default=str, sort_keys=True, separators=(",", ":")))
