"""ALIDADE. Exact laws of event observations under three polarity relations."""

import json
from fractions import Fraction
from itertools import product
from math import prod

SIGMAS = (-1, 0, 1)
TOOLS = ((1, 1), (4, -2), (7, 1))  # (8p, d)
CHANNELS = ("F", "Z", "E")


def tool_prior(sigma):
    for p8, d in TOOLS:
        flipped = 2 + sigma * d
        yield p8, 0, Fraction(4 - flipped, 12)
        yield p8, 1, Fraction(flipped, 12)


def event_law(channel, p8, polarity):
    """FZ denotes two readings of a single event, ordered 00, 01, 10, 11."""
    masses = [0] * (4 if channel == "FZ" else 2)
    for f, noise in product((0, 1), repeat=2):
        error = polarity ^ noise
        z = f ^ error
        observed = {"F": f, "Z": z, "E": error, "FZ": 2 * f + z}[channel]
        masses[observed] += (p8 if f else 8 - p8) * (1 if noise else 7)
    return tuple(Fraction(mass, 64) for mass in masses)


def joint_law(events, sigma, *, fresh=False):
    """Hold sigma fixed. Redraw the tool between events only in the fresh arm."""
    if fresh:
        marginals = [joint_law((channel,), sigma) for channel in events]
        return tuple(prod(row) for row in product(*marginals))

    law = [Fraction(0)] * (2 ** sum(map(len, events)))
    for p8, polarity, prior in tool_prior(sigma):
        factors = [event_law(channel, p8, polarity) for channel in events]
        for i, row in enumerate(product(*factors)):
            law[i] += prior * prod(row)
    if sum(law) != 1 or min(law) < 0:
        raise ArithmeticError("invalid observation law")
    return tuple(law)


def total_variation(left, right):
    return sum(abs(x - y) for x, y in zip(left, right, strict=True)) / 2


def parity_signal(law, mask):
    """Expected +1 for odd parity of selected bits and -1 for even."""
    return sum(
        mass if (outcome & mask).bit_count() % 2 else -mass
        for outcome, mass in enumerate(law)
    )


def compare(events, mask, *, fresh):
    laws = {s: joint_law(events, s, fresh=fresh) for s in SIGMAS}
    return {
        "laws": laws,
        "law_classes": len(set(laws.values())),
        "tv_minus_zero": total_variation(laws[-1], laws[0]),
        "tv_zero_plus": total_variation(laws[0], laws[1]),
        "tv_minus_plus": total_variation(laws[-1], laws[1]),
        "signal_mean": {s: parity_signal(law, mask) for s, law in laws.items()},
    }


def observation(events, mask):
    return {
        "chain": ",".join(events) if "FZ" in events else "".join(events),
        "signal_mask": mask,
        "same": compare(events, mask, fresh=False),
        "fresh": compare(events, mask, fresh=True),
    }


def study():
    rows = [
        observation(events, (1 << n) - 1)
        for n in range(1, 4)
        for events in product(CHANNELS, repeat=n)
    ]
    # For FFE, E[2*(F1 xor F2 xor E3)-1] averages
    # (1-2p)^2 * 3*sigma*d/8 over p. Two verified events expose the
    # same contrast via F1 xor F2 xor E2 = F1 xor Z2.
    verified = [observation(("FZ",), 0b11), observation(("FZ", "FZ"), 0b1001)]
    return {
        "study": "ALIDADE",
        "law_order": "lexicographic observation bits, earliest first, F before Z within a verified event",
        "signal": "+1 for odd parity under signal_mask, -1 otherwise",
        "representative": "FFE uses F1 xor F2 xor E3. FZ,FZ uses F1 xor Z2.",
        "identified": {
            arm: [r["chain"] for r in rows if r[arm]["law_classes"] == len(SIGMAS)]
            for arm in ("same", "fresh")
        },
        "rows": rows,
        "verified": verified,
    }


if __name__ == "__main__":
    print(json.dumps(study(), default=str, indent=2, sort_keys=True))
