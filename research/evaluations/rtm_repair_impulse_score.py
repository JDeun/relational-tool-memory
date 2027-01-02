"""R6839. Reuse paired development utilities after freezing the impulse decisions."""

import numpy as np
import rtm_repair_contrast_data as dev
import rtm_repair_impulse_data as src

io, PINS, REG = src.io, src.PINS, src.REG
LOCK = "6c4084b536d385c818d80fd54e96a6ded705d4245517a2e81eac5785c5ad93a7"
COMMIT = "c95c8c145e56e06ce6f74489fa4c24d0453bc965"
DEST = src.file(6839, "score")


def grade(choice, edge, pairs, r):
    if (
        choice.shape != (2, len(src.READERS), 48, 2, 2, 16)
        or edge.shape != (48, 2, 16)
        or pairs.shape != (6, 2, 2, 2)
        or not np.array_equal(np.sort(pairs.ravel()), np.arange(48))
        or not np.isfinite(edge).all()
        or abs(edge).max() > 1 + 1e-12
        or not np.isin(choice, [-1, 0, 1]).all()
        or r.shape != choice.shape[:3]
        or not np.isfinite(r).all()
        or r.min() < 0
        or r.max() > 1
    ):
        raise ValueError("Unexpected paired development records")
    priority = np.empty(48, int)
    priority[pairs] = np.arange(2)
    delta = (r - 0.5) * (1 - 2 * priority)
    hit = np.where(abs(delta) <= 1e-12, 0.5, (delta > 0).astype(float))
    path = 0.61375 + 0.21375 * choice * edge[None, None, :, None]
    return {"edge": edge, "path": path, "pairs": pairs, "hit": hit}


def report():
    if PINS[6838] != LOCK:
        raise ValueError("Unexpected prediction lock")
    votes = io.load(src.file(6838, "policy"), LOCK)
    reference = io.load(dev.file(6832, "score"), PINS[6832])
    fixed = io.load(dev.file(6831, "policy"), PINS[6831])
    # Compare the same history and display placements before grading.
    np.testing.assert_array_equal(
        votes["choice"][:, [2, 3, 4, 5, 7]], fixed["choice"][:, [4, 5, 9, 8, 0]]
    )
    out = grade(
        votes["choice"], reference["edge"], reference["pairs"], votes["probability"]
    )
    return {
        "run": 6839,
        "registration": REG,
        "sources": [PINS[n] for n in (6831, 6832, 6838)],
        "readers": src.READERS,
        "models": src.MODELS,
        "commit": COMMIT,
        "freeze": LOCK,
        "layout": "Reused R6832 utilities. Path by model, reader, request, damage, population, path. Hit by model, reader and request. Pairs by tool, language, mention order and priority.",
    }, out


if __name__ == "__main__":
    io.save(DEST, *report())
