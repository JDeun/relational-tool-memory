"""THORIUM. Decode all four answers jointly, using integer masses.

For A=S0*W, B=S1*W, the full conditional mass up to a common factor is

 (1+tW)(1+uA) [1+3vkA/4+B(vd+3hA/4)].

Here h,d,k are the prior means of H,D,HD, t=3J/4, v=3Y/4, and u
is 0 or ±4/5. The W mode is uniquely J. For fixed A maximize over B
by taking the sign of vd+3hA/4, with +1 at zero. The bracket after
maximization is between 7/16 and 49/16 for every possible joint prior:
|3vk/4| <= 9/16 and |vd+3hA/4| <= 3/2. Its ratio is at most seven.
Matching aligned X votes gains a factor nine, so A must agree with X.

For split X the difference of the two bracket maxima (A=+1 minus A=-1)
is Y*(18k+24 sign(dh) min(|d|,|h|))/16. Thus k alone need not suffice.
The grid checks are exact algebra, not equally likely samples.
"""

import json
from itertools import product

SIGNS = (-1, 1)
WORLDS = tuple(product(SIGNS, repeat=2))
TRUTHS = tuple(product(SIGNS, repeat=3))
CASES = tuple(product((-2, 0, 2), SIGNS, SIGNS))
TOTAL = 20


def grid():
    for i in range(TOTAL + 1):
        for j in range(TOTAL - i + 1):
            for k in range(TOTAL - i - j + 1):
                yield i, j, k, TOTAL - i - j - k


def moments(weights):
    return tuple(
        sum(value * factor for value, factor in zip(weights, axis, strict=True))
        for axis in zip(*[(h, d, h * d) for h, d in WORLDS], strict=True)
    )


def sign(x):
    return 1 if x >= 0 else -1


def decode(weights, case):
    """Return the joint mode (A,B,W); ties prefer the larger (A,B)."""
    x, y, j = case
    h, d, k = moments(weights)
    if x:
        a = sign(x)
    else:
        a = sign(18 * y * k + 12 * (abs(y * d + h) - abs(y * d - h)))
    b = sign(y * d + h * a)
    return a, b, j


def truth_masses(weights, case):
    """Sum the original priors and conditional likelihoods over H,D."""
    x, y, j = case
    cells = {}
    for s0, s1, w in TRUTHS:
        # Both orders of the split vote count.
        xvotes = 6 if x == 0 else (2 + x // 2 * s0 * w) ** 2
        mass = (
            xvotes
            * (4 + 3 * j * w)
            * sum(
                weight * (4 + 3 * h * s0 * s1) * (4 + 3 * y * s1 * w * d)
                for weight, (h, d) in zip(weights, WORLDS, strict=True)
            )
        )
        cells[(s0 * w, s1 * w, w)] = mass
    return cells


def answers(action):
    a, b, w = action
    return a * w, b * w, a * b, w


def assess(cells):
    best = max(cells.values())
    modes = [key for key, mass in cells.items() if mass == best]
    # Expected total hits is maximal iff every nonzero marginal sign agrees.
    margins = tuple(
        sum(mass * answers(key)[i] for key, mass in cells.items()) for i in range(4)
    )

    def compatible(key):
        return all(s * m >= 0 for s, m in zip(answers(key), margins, strict=True))

    ordinary = tuple(map(sign, margins))
    selected = max(modes)
    return selected, {
        "joint_tie": len(modes) > 1,
        "marginal_tie": 0 in margins,
        "conflict": not any(map(compatible, modes)),
        "selected_misses_average": not compatible(selected),
        "plus_rule_misses_joint": all(answers(key) != ordinary for key in modes),
    }


def run():
    counts = {
        kind: dict.fromkeys(
            (
                "rows",
                "a_plus",
                "joint_tie",
                "marginal_tie",
                "conflict",
                "selected_misses_average",
                "plus_rule_misses_joint",
                "mismatch",
                "against_x",
            ),
            0,
        )
        for kind in ("aligned", "split")
    }
    examples = {}
    witness = None
    histories = 0
    for weights in grid():
        histories += 1
        h, d, k = moments(weights)
        for case in CASES:
            x = case[0]
            row = counts["aligned" if x else "split"]
            action = decode(weights, case)
            exact, flags = assess(truth_masses(weights, case))
            row["rows"] += 1
            row["a_plus"] += action[0] == 1
            row["mismatch"] += action != exact
            row["against_x"] += x * action[0] < 0
            for key, flag in flags.items():
                row[key] += flag
            if (
                case == (0, 1, 1)
                and k > 0
                and not flags["joint_tie"]
                and witness is None
            ):
                examples[k, action[0]] = {
                    "weights": weights,
                    "moments_x20": [h, d, k],
                    "mode": action,
                }
                if (k, -action[0]) in examples:
                    witness = {
                        "case": case,
                        "examples": [examples[k, a] for a in SIGNS],
                    }
    assert histories == 1771
    assert all(row["mismatch"] == row["against_x"] == 0 for row in counts.values())
    assert witness is not None
    return {"histories": histories, "counts": counts, "witness": witness}


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True))
