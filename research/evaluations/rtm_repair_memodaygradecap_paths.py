"""R9533. Enumerate every distinct relevance interval before using test outcomes."""

import itertools
from fractions import Fraction

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodayearlygate_data as e
import rtm_repair_memodaytailpair_data as pair
from rtm_prefix_locks import PINS
from rtm_repair_memodaymixfit_fit import heads
from rtm_repair_memodayreflect_linear import predict

REG = "2287d4960e44c3178b6eb89c6c6db56be86d9caa"
NAMES = ("paths", "score", "verify")


def file(n, label):
    if n not in range(9533, 9536) or label != NAMES[n - 9533]:
        raise ValueError("Unknown bound stage")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaygradecap-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 9533]), PINS[n])


def partition(base, delta):
    if (
        delta.ndim != 3
        or delta.shape[1] != len(base)
        or not all(np.isfinite(x).all() for x in (base, delta))
    ):
        raise ValueError("One common default score per question required")
    roots = {Fraction(0), Fraction(1)}
    crossing = {}
    for idx in np.ndindex(delta.shape):
        a = float(base[idx[1]])
        d = float(delta[idx])
        # A zero change always uses the default, even at q=1.
        if d == 0 or (a > 0) == (d > 0):
            continue
        root = Fraction(a) / (Fraction(a) - Fraction(d))
        roots.add(root)
        crossing[idx] = root
    ordered = sorted(roots)
    grid = [ordered[0]]
    for l, r in itertools.pairwise(ordered):
        grid.extend(((l + r) / 2, r))
    lookup = {q: i for i, q in enumerate(grid)}
    edge = np.full(delta.shape, len(grid), np.int32)
    for idx, r in crossing.items():
        # Positive to nonpositive switches at the root. The reverse switches after.
        edge[idx] = lookup[r] + int(delta[idx] > 0)
    return np.array(list(map(str, grid))), edge


def report():
    frozen = e.read(9523)
    fit = pair.read(9486)
    base = frozen["scores"][:, 2, 4].reshape(2, 256)
    margin = frozen["margin"].reshape(2, 256)
    delta = np.empty((2, 2, 256, 9))
    edges = []
    grids = {}
    for i, k in enumerate("qg"):
        raw = e.read(9521 + i)
        head = heads(fit, i)

        def score(rows, head=head):
            return np.stack([predict(x, head, "avgZ") for x in rows]).reshape(-1, 256)

        delta[i, 0] = (score(raw["shifted"][0]) - score(raw["z"]).mean(0)).T
        z = frozen["scores"][i, 6]
        delta[i, 1] = (z - z[4]).reshape(9, 256).T
        delta[i, :, :, 4] = 0.0
        grids[k + "_grid"], edge = partition(base[i], delta[i])
        edges.append(edge)
    return {
        "run": 9533,
        "registration": REG,
        "sources": [PINS[n] for n in (9486, 9521, 9522, 9523)],
        "layout": "Default a, selector margin and signed response by model, internal/direct z, item and trust tick. Neutral ticks and exact zero response use the default. Fraction grids include roots and interval midpoints. Edge is first sign change index or grid length.",
    }, {"a": base, "margin": margin, "delta": delta, "edge": np.stack(edges), **grids}


if __name__ == "__main__":
    io.save(file(9533, "paths"), *report())
