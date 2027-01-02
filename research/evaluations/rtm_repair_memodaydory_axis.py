"""What six pairs of answers can one antisymmetric final readout reproduce?"""

from itertools import product

import numpy as np

PATHS = (15, 12, 8, 11, 24, 26)
SUBSETS = {
    "anchors": (0, 1),
    "immediate": (0, 1, 2, 3),
    "delayed": (0, 1, 4, 5),
    "joint": tuple(range(6)),
}


def ranks():
    """Weak orders of two nonnegative gains and one strictly positive reference."""
    return np.asarray(
        [
            (a, b, c)
            for a, b, c in product(range(4), range(4), range(1, 4))
            if {0, a, b, c} == set(range(max(a, b, c) + 1))
        ],
        dtype=np.int64,
    )


def patterns():
    """MSB first per path, adjacent predictions for sources A and B."""
    return (
        ((np.arange(4096)[:, None] >> np.arange(11, -1, -1)) & 1)
        .reshape(4096, 6, 2)
        .astype(bool)
    )


def possible(bits, known):
    """A strict threshold for each side, with slopes constrained to opposite signs."""
    if (
        not all(
            isinstance(x, np.ndarray) and x.dtype == np.bool_ for x in (bits, known)
        )
        or bits.ndim != 3
        or bits.shape[1:] != (6, 2)
        or not len(bits)
        or known.shape != bits.shape
    ):
        raise ValueError("Expected six A/B boolean readings and an equally sized mask")
    yes = bits & known
    no = ~bits & known
    orders = ranks()
    table = np.empty((len(bits), len(orders)), bool)
    for j, (a, b, c) in enumerate(orders):
        t = np.array([0, c, a, -a, b, -b])[:, None]
        # ±4 are outside every ranked value. Missing one class is feasible.
        ups = np.where(yes, t, 4).min(1) > np.where(no, t, -4).max(1)
        downs = np.where(yes, t, -4).max(1) < np.where(no, t, 4).min(1)
        table[:, j] = (ups[:, 0] & downs[:, 1]) | (downs[:, 0] & ups[:, 1])
    return table


def summary(table):
    order = ranks()
    if (
        not isinstance(table, np.ndarray)
        or table.dtype != np.bool_
        or table.ndim != 2
        or table.shape[1] != len(order)
        or not len(table)
    ):
        raise ValueError("Expected a nonempty order table")
    misses = (~table).sum(0)
    bad = np.flatnonzero(~table.any(1))
    return {
        "pairs": len(table),
        "impossible": bad.tolist(),
        "localMisses": len(bad),
        "commonMisses": int(misses.min()),
        "bestOrders": order[misses == misses.min()].tolist(),
        "byOrder": misses.tolist(),
    }


def describe(scores, order, full):
    """Only after primary verification. No truth values enter the diagnosis."""
    if (
        scores.shape != (30, 8, 4, 2)
        or scores.dtype != np.float32
        or not np.isfinite(scores).all()
        or not np.array_equal(order, ranks())
        or full.dtype != np.bool_
        or full.shape != (4096, len(order))
    ):
        raise ValueError("Expected a complete holdback measurement and verified grid")
    x = scores[list(PATHS)].astype(float).reshape(6, 32, 2).transpose(1, 0, 2)
    bits = x > 0
    encoded = bits.reshape(32, 12).astype(int) @ (1 << np.arange(11, -1, -1))
    pattern = np.arange(4096)
    out = {}
    for name, parts in SUBSETS.items():
        present = np.zeros_like(bits)
        present[:, list(parts)] = True
        info = {}
        for mode, known in (
            ("exact", present),
            ("sensitivity", present & (np.abs(x) > 1e-5)),
        ):
            table = possible(bits, known)
            # Check every partial pattern by matching all completions in the sealed grid.
            masks = known.reshape(32, 12).astype(int) @ (1 << np.arange(11, -1, -1))
            for i, (v, m) in enumerate(zip(encoded, masks, strict=True)):
                completions = ((pattern ^ v) & m) == 0
                if not np.array_equal(table[i], full[completions].any(0)):
                    raise ArithmeticError("Disagreement with the completion grid")
            info[mode] = {**summary(table), "unknown": int((present & ~known).sum())}
        if any(
            info["sensitivity"][k] > info["exact"][k]
            for k in ("localMisses", "commonMisses")
        ):
            raise ArithmeticError("Removing sign constraints must preserve feasibility")
        out[name] = info
    return out
