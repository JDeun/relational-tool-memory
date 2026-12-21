"""R6903. Independently sum latent settings, probe errors and memory updates."""

from fractions import Fraction
from itertools import product

import numpy as np
import rtm_repair_dispatch_data as src

io, PINS, REG = src.io, src.PINS, src.REG
STATES = tuple(product((-1, 1), repeat=2))
MASS = 4 * 5 * 8


def requested(data):
    """Recover the requested tool from the question, independent of the shuffle."""
    from rtm_repair_dispatch_en import EN
    from rtm_repair_dispatch_ko import KO

    lookup = {
        prefix + question: tool
        for prefix, questions in (("Request: ", EN), ("요청: ", KO))
        for tool in range(6, 12)
        for question in questions[tool]
    }
    pair, prompt = data["pair"], data["prompt"]
    if len(lookup) != 24 or pair.shape != (96, 2) or prompt.shape != (96, 2):
        raise ValueError("Incomplete dispatch questions")
    keys, sides = set(), []
    for (a, b), both in zip(pair[48:], prompt[48:], strict=True):
        questions = {
            text.split("\n")[2] if text.count("\n") >= 2 else "" for text in both
        }
        if len(questions) != 1 or a not in range(6, 12) or b != 6 + (int(a) - 5) % 6:
            raise ValueError("Ambiguous request or unexpected test edge")
        question = questions.pop()
        target = lookup.get(question)
        if target not in (a, b) or (a, question) in keys:
            raise ValueError("Duplicate question or missing requested tool")
        keys.add((a, question))
        sides.append(int(target == b))
    return np.array(sides)


def joint(relation, strong):
    """Integer masses of all four target pairs crossed with all four replies."""
    counts = np.empty((4, 4), dtype=int)
    for t, (a, b) in enumerate(STATES):
        for j, observed in enumerate(STATES):
            yes = STATES[t][strong] == observed[strong]
            weak = STATES[t][1 - strong] == observed[1 - strong]
            counts[t, j] = (
                (1 + relation * a * b) * (4 if yes else 1) * (5 if weak else 3)
            )
    if counts.sum() != MASS:
        raise ValueError("Invalid latent probability table")
    return counts


def history(counts, n):
    """Expand the agreement-count distribution by exact sequential convolution."""
    agree = int(counts[:, (0, 3)].sum())
    weights = [1]
    for _ in range(n):
        weights = [
            a * (MASS - agree) + b * agree
            for a, b in zip([*weights, 0], [0, *weights], strict=True)
        ]
    return [Fraction(x, MASS**n) for x in weights]


def transitions(flip):
    """Joint target and post-update memory law given strong side, case and mode."""
    if (
        flip.shape != (17, 21)
        or not np.isfinite(flip).all()
        or flip.min() < 0
        or flip.max() > 1
        or flip[:, 10].any()
    ):
        raise ValueError("Invalid override probabilities")
    rule = [[Fraction(float(v)) for v in row] for row in flip]
    mass = np.full((2, 3, 4, 4, 4), Fraction(0), dtype=object)
    for old in (-1, 1):
        prior = history(joint(old, 0), 16)
        # Conditional on the old sign, integrate old evidence only once.
        change = [
            sum(p * w for p, w in zip(prior, col, strict=True))
            for col in zip(*rule, strict=True)
        ]
        for case, relation in enumerate((old, 0, -old)):
            current = history(joint(relation, 0), 20)
            switch = {
                s: sum(
                    p * w
                    for k, (p, w) in enumerate(zip(current, change, strict=True))
                    if (k - 10) * s < 0
                )
                for s in (-1, 1)
            }
            for strong in (0, 1):
                table = joint(relation, strong)
                for target, obs in np.ndindex(4, 4):
                    # Each old relation has probability one half.
                    weight = Fraction(int(table[target, obs]), 2 * MASS)
                    if not weight:
                        continue
                    weak_bit = 1 << strong
                    damaged = obs ^ weak_bit
                    for mode, state in enumerate(
                        (obs, obs, damaged, damaged ^ weak_bit)
                    ):
                        a, b = STATES[state]
                        p = 0 if mode == 1 else switch[a * b]
                        row = mass[strong, case, mode, target]
                        row[state] += weight * (1 - p)
                        row[state ^ weak_bit] += weight * p
    if not (mass.sum((-1, -2)) == 1).all():
        raise ValueError("Lost probability mass")
    return mass.astype(float)


def expected(flip, choice, side):
    if (
        choice.shape != (2, 9, 48, 4)
        or not np.isin(choice, [-1, 0, 1]).all()
        or side.shape != (48,)
        or side.dtype.kind not in "iu"
        or not np.isin(side, [0, 1]).all()
        or not np.array_equal(src.SIGNS, STATES)
        or src.READERS[6] != "strong"
        or src.READERS[8] != "oracle"
    ):
        raise ValueError("Invalid decisions, tool IDs or state order")
    mass = transitions(flip)
    out = np.zeros((2, 9, 3, 4, 48))
    signs = np.asarray(STATES)
    for strong in range(2):
        decision = choice.astype(float)
        decision[:, 6] = signs[:, strong]
        decision[:, 8] = signs[:, side].T
        for target in range(4):
            hit = (1 + decision * signs[target, side, None]) / 2
            out += np.einsum("mrts,chs->mrcht", hit, mass[strong, :, :, target]) / 2
    return out


def verify(data, policy, score):
    side = requested(data)
    if not np.array_equal(side, score["side"]):
        raise ValueError("Requested side mismatch")
    rate = score["rate"]
    if rate.shape != (2, 9, 3, 4, 48) or not np.isfinite(rate).all():
        raise ValueError("Invalid score panel")
    replay = expected(data["flip"], policy["choice"], side)
    for values in (rate, replay):
        np.testing.assert_array_equal(values[:, :, :, 0], values[:, :, :, 3])
    error = abs(rate - replay).max(axis=-1)
    if error.max() >= 1e-12:
        raise ValueError("Expected response hit mismatch")
    return {
        "passed": np.asarray(True),
        "maxError": np.asarray(error.max()),
        "error": error,
        "checked": np.asarray(rate.size),
    }


def report():
    data = io.load(src.DEST, PINS[6898])
    policy = io.load(src.file(6901, "policy"), PINS[6901])
    score = io.load(src.file(6902, "score"), PINS[6902])
    return {
        "run": 6903,
        "registration": REG,
        "sources": [PINS[n] for n in (6898, 6901, 6902)],
        "layout": "Maximum ticket error by model, reader, relation and mode. Exact latent state and observation counts for both strong sides.",
    }, verify(data, policy, score)


if __name__ == "__main__":
    io.save(src.file(6903, "verify"), *report())
