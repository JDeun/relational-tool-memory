"""R6137. Discover candidate pairs from saved evidence and choose a diagnostic call."""

from itertools import combinations

import numpy as np
import rtm_repair_fork_data as data

io = data.io
PINS = data.PINS
DEST = data.data.file(6137, "fork-plan")
HYPOTHESES = [
    (axes, bit)
    for size in (1, 2)
    for axes in combinations(range(4), size)
    for bit in (0, 1)
]


def predictions(x):
    if x.ndim != 2 or x.shape[1] != 4 or not np.isin(x, [0, 1]).all():
        raise ValueError("Expected four binary settings")
    return np.stack([(x[:, axes].sum(1) + bit) % 2 == 0 for axes, bit in HYPOTHESES])


def decide(old, query, stored):
    # No hidden rule, corruption position, or ordered experiment ID.
    x = np.concatenate((old, query))
    lex = np.lexsort(x.T[::-1])
    p = predictions(x)
    errors = (p[None, :, : len(old)] != stored[:, None]).sum(-1)
    keep = errors == errors.min(1, keepdims=True)
    yes = keep.astype(int) @ p.astype(int)
    size = keep.sum(1, keepdims=True)
    worst = np.maximum(yes, size - yes)
    old_indices = lex[lex < len(old)]
    recheck = old_indices[worst[:, old_indices].argmin(1)]
    diagnostic = lex[worst[:, lex].argmin(1)]
    return {
        "keep": keep,
        "first": yes[:, len(old) :] / size,
        "selected": np.stack((recheck, diagnostic), axis=1),
        "errors": errors,
        "worst": worst,
    }


def report():
    v = io.load(data.DEST, PINS[6136])
    choices = decide(v["old"], v["query"], v["stored"])
    return {
        "run": 6137,
        "registration": data.REG,
        "source": PINS[6136],
        "hypotheses": HYPOTHESES,
        "layout": "Twenty single and two-setting hypotheses. Ties in minimum disagreement all retained. Indices into concatenated old and query. First inspection arm revisits history, second minimizes largest surviving set.",
    }, choices


if __name__ == "__main__":
    io.save(DEST, *report())
