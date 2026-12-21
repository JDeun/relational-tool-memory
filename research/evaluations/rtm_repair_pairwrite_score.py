"""R6848. Score after freezing all six priors on both models."""

import numpy as np
import rtm_repair_pairwrite_data as src
from rtm_repair_focus_tools import FAMILIES

io, PINS, REG = src.io, src.PINS, src.REG
LOCK = "4b2af6ce0dfe01d8845220cbddf7704622abacfef4d5b5113ad60a2e5cb1f428"
COMMIT = "1b1cb5d924fe40b673acf54e852a6d07aaff6f69"
DEST = src.file(6848, "score")


def align(prompt):
    from rtm_repair_recheck_en import EN
    from rtm_repair_recheck_ko import KO

    lookup = {s.split("\n")[0]: i for i, s in enumerate(prompt[:, 0, 0])}
    if len(lookup) != 48:
        raise ValueError("Duplicate tickets")
    pairs = np.empty((6, 2, 2, 2), int)
    for a, b, c, d in np.ndindex(pairs.shape):
        title = FAMILIES[a] + " update. " + (EN, KO)[b][a][c][d]
        pos = lookup[title]
        if any(t.split("\n")[0] != title for t in prompt[pos].flat):
            raise ValueError("Mismatched text")
        pairs[a, b, c, d] = pos
    order = np.random.default_rng(src.SEED).permutation(48)
    np.testing.assert_array_equal(pairs.ravel()[order], np.arange(48))
    return pairs


def grade(prob, pairs):
    if (
        prob.shape != (2, 6, 48)
        or not np.isfinite(prob).all()
        or prob.min() < 0
        or prob.max() > 1
        or pairs.shape != (6, 2, 2, 2)
        or not np.array_equal(np.sort(pairs.ravel()), np.arange(48))
    ):
        raise ValueError("Bad requests or forecasts")
    y = np.empty(48, int)
    y[pairs] = [1, 0]
    margin = (prob - 0.5) * (2 * y - 1)
    return {
        "pairs": pairs,
        "hit": np.where(abs(margin) <= 1e-12, 0.5, (margin > 0).astype(float)),
        "brier": (prob - y) ** 2,
    }


def report():
    if PINS[6847] != LOCK:
        raise ValueError("Wrong forecast lock")
    q = io.load(src.file(6847, "policy"), LOCK)
    data = io.load(src.DEST, PINS[6844])
    for k, v in src.prepare().items():
        np.testing.assert_array_equal(data[k], v)
    return {
        "run": 6848,
        "registration": REG,
        "sources": [PINS[n] for n in (6844, 6847)],
        "commit": COMMIT,
        "freeze": LOCK,
        "models": src.MODELS,
        "readers": src.READERS,
        "layout": "Position by library, language, mention order and priority. Hits and Brier losses by model, reader and ticket.",
    }, grade(q["probability"], align(data["prompt"]))


if __name__ == "__main__":
    io.save(DEST, *report())
