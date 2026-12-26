"""Exact replay of historical preference and every eight-read key decision."""

from fractions import Fraction
from functools import cache
from itertools import product
from math import comb, prod

import numpy as np


def _preference():
    """Count wins, losses and ties over the eight past rounds."""
    # The two distinct sites share the error and copy rates within a round.
    # Their mismatch indicators are independent only given those rates.
    scale = 8 * 32**2
    win = loss = 0
    for e, c in product((1, 12), range(3)):
        independent = 2 * e * (32 - e)
        good = (8 - c) * independent
        bad = (8 - 4 * c) * independent
        win += good * (scale - bad)
        loss += bad * (scale - good)
    total = 6 * scale**2
    tie = total - win - loss
    favorable = 0
    for wins in range(9):
        for losses in range(min(wins, 8 - wins) + 1):
            count = comb(8, wins) * comb(8 - wins, losses)
            weight = win**wins * loss**losses * tie ** (8 - wins - losses)
            favorable += (1 if wins == losses else 2) * count * weight
    return Fraction(favorable, 2 * total**8)


# A site has one latent change, two independent errors, and an effective
# copy probability with denominator eight. Leave unused draws unconstrained.
_SCALE = 8 * 32**3
_WORLDS = tuple(product((1, 12), range(3), range(2)))


@cache
def _site(observation, mode, world):
    change, copies, effective = world
    error = 13 - change
    first = observation[0]
    mass = 0
    for moved in (0, 1):
        w = (change if moved else 32 - change) * (
            error if first != moved else 32 - error
        )
        if len(observation) == 1:
            mass += w * 8 * 32
        else:
            second = observation[1]
            selected = observation[2 + mode]
            copy = copies * (1 if selected == effective else 4)
            fresh = error if second != moved else 32 - error
            mass += w * (copy * 32 * (first == second) + (8 - copy) * fresh)
    return mass


def _likelihood(transcript, mode):
    """Evaluate the whole path from the recorded first and second replies."""
    pad = _SCALE ** (8 - len(transcript))
    return [
        pad * prod(_site(obs, mode, world) for obs in transcript) for world in _WORLDS
    ]


def verify(plan, table, belief, preference):
    """Audit action, key and terminal tables without observing any study outcomes."""
    for field, shape, dtype in (
        ("action", (256,), np.int8),
        ("key", (3, 256), np.int8),
        ("flip", (256, 6), np.bool_),
    ):
        if (
            field not in plan
            or plan[field].shape != shape
            or plan[field].dtype != dtype
        ):
            raise ValueError(f"Invalid {field} layout")
    if plan["action"][0] != 0 or (plan["key"][:, 0] != -1).any():
        raise ValueError("Invalid unused heap slot")
    accuracy = _preference()
    if preference != accuracy:
        raise ValueError("Incorrect historical preference accuracy")
    # Match, independent, reversed have prior weights 1/2, 1/4 and 1/4.
    informed = accuracy / 2 + Fraction(1, 8) + (1 - accuracy) / 4
    priors = (Fraction(1, 2), informed)
    ties = [0, 0]
    switches = [0, 0]
    nearest = [None, None]
    retries = terminal_ties = 0
    totals = [[0] * len(_WORLDS) for _ in range(3)]
    paths = {1: ()}
    for node in range(1, 512):
        # Rank sites by first visit. A retry consumes the earliest singleton
        # matching the requested class. Preserve the order of both observations.
        tape = paths.pop(node)
        labels = [1 + obs[0] if len(obs) == 1 else 3 + obs[0] + obs[1] for obs in tape]
        state = tuple(labels.count(i) for i in range(1, 6))
        if node >= 256:
            p = np.asarray(belief[state], dtype=np.float64)
            if p.shape != (6,) or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
                raise ValueError("Invalid frozen source beliefs")
            if not np.array_equal(plan["flip"][node - 256], p > 0.5):
                raise ValueError(f"Incorrect source decision at leaf {node}")
            terminal_ties += int((p == 0.5).sum())
            for mode in range(3):
                for i, mass in enumerate(_likelihood(tape, mode)):
                    totals[mode][i] += mass
            continue
        action = table[state]
        if action not in (0, 1, 2) or action != plan["action"][node]:
            raise ValueError(f"Incorrect action at node {node}")
        keys = [-1, -1, -1]
        if action:
            if action not in labels:
                raise ValueError("Retry requested without a matching first reply")
            retries += 1
            site = labels.index(action)
            keys[0] = 0
            for i, start in enumerate(priors):
                masses = _likelihood(tape, i + 1)
                keep = sum(masses[::2]) * start.numerator
                invert = sum(masses[1::2]) * (start.denominator - start.numerator)
                if keep + invert == 0:
                    raise ValueError("Impossible decision prefix")
                keys[i + 1] = int(invert > keep)
                switches[i] += keys[i + 1]
                if keep == invert:
                    ties[i] += 1
                else:
                    gap = Fraction(abs(invert - keep), 2 * (invert + keep))
                    if nearest[i] is None or gap < nearest[i]:
                        nearest[i] = gap
        if not np.array_equal(plan["key"][:, node], keys):
            raise ValueError(f"Incorrect key at node {node}")
        for bit in (0, 1):
            child = list(tape)
            if action:
                child[site] = (*tape[site], bit, *keys)
            else:
                child.append((bit,))
            paths[2 * node + bit] = tuple(child)
    if any(total != _SCALE**8 for row in totals for total in row):
        raise ArithmeticError("Incomplete probability mass over terminal paths")
    return {
        "reproduced": True,
        "preference": float(accuracy),
        "preferenceExact": str(accuracy),
        "informedPrior": float(informed),
        "internalNodes": 255,
        "leaves": 256,
        "retryNodes": retries,
        "updates": ["current", "historyAndCurrent"],
        "tieNodes": ties,
        "invertNodes": switches,
        "closestNonTieToHalf": [float(x) if x is not None else None for x in nearest],
        "terminalTies": terminal_ties,
        "normalizedWorlds": len(_WORLDS) * len(totals),
    }
