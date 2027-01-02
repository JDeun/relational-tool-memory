"""R9535. Integer sign certificates and suffix optimization on the ordered grid."""

from fractions import Fraction
from itertools import pairwise

import numpy as np
import rtm_repair_memodayearlygate_data as early
import rtm_repair_memodaygradegate_measure as graded
import rtm_repair_memodaytailpair_data as pair
from rtm_repair_memodaymixfit_fit import heads
from rtm_repair_memodaytailpair_audit import project

eq = np.testing.assert_array_equal


def check_grid(a, delta, edge, strings):
    """For linear scores, a sign certificate at adjacent grid points suffices."""
    grid = [Fraction(v) for v in strings]
    if not grid or grid[0] != 0 or grid[-1] != 1 or grid != sorted(set(grid)):
        raise ValueError("Invalid weight grid")
    if edge.dtype.kind not in "iu" or np.any((edge < 1) | (edge > len(grid))):
        raise ValueError("Invalid transition index")
    roots = {Fraction(0), Fraction(1)}
    for arm, i, tick in np.ndindex(delta.shape):
        left = float(a[i])
        right = float(delta[arm, i, tick]) or left
        u, d = left.as_integer_ratio()
        v, e = right.as_integer_ratio()
        # The numerator at weight p/q has sign (q-p)U + pV.
        start, end = u * e, v * d
        if start != end:
            root = Fraction(start, start - end)
            if 0 < root < 1:
                roots.add(root)
        k = int(edge[arm, i, tick])
        for j in (k - 1, k, len(grid) - 1):
            if j == len(grid):
                continue
            p, q = grid[j].numerator, grid[j].denominator
            positive = (q - p) * start + p * end > 0
            if positive != ((start > 0) ^ (j >= k)):
                raise AssertionError(("Wrong sign boundary", arm, i, tick, k, j))
    unique = sorted(roots)
    if grid[::2] != unique or grid[1::2] != [(x + y) / 2 for x, y in pairwise(unique)]:
        raise AssertionError("Incomplete roots or open intervals")
    return len(grid)


def check_source(paths):
    ref = early.read(9523)
    params = pair.read(9486)
    eq(paths["margin"], ref["margin"].reshape(2, 256))
    eq(paths["a"], ref["scores"][:, 2, 4].reshape(2, 256))
    eq(paths["delta"].shape, (2, 2, 256, 9))
    eq(paths["edge"].shape, paths["delta"].shape)
    for key in ("margin", "a", "delta"):
        eq(paths[key].dtype, np.float64)
        if not np.isfinite(paths[key]).all():
            raise ValueError("Nonfinite coefficients")
    eq(paths["delta"][..., 4], 0)
    for i in range(2):
        raw = early.read(9521 + i)
        head = heads(params, i)
        z = project(raw["z"], head, "avgZ")
        difference = project(raw["shifted"][0], head, "avgZ") - z.mean(0)
        difference[4] = 0
        d, b = paths["delta"][i]
        np.testing.assert_allclose(d, difference.reshape(9, 256).T, atol=1e-9, rtol=0)
        eq(
            np.where(d == 0, paths["a"][i, :, None], d),
            ref["scores"][i, 7].reshape(9, 256).T,
        )
        direct = ref["scores"][i, 6].reshape(9, 256)
        eq(b, (direct - direct[4]).T)


def signed_mass(index, truth, tick):
    """Reconstruct signed label counts from bit positions in the report IDs."""
    eq(tick.shape, truth.shape)
    if not np.isin(tick, np.arange(9)).all() or not np.isin(truth, (-1, 1)).all():
        raise ValueError("Invalid direction or confidence tick")
    out = np.zeros((16, 16, 9), np.int64)
    for site in range(32):
        ctx = site % 16
        entries = index[4 * ctx : 4 * ctx + 4].reshape(16, 2)
        target = 1 - 2 * ((entries.astype(int) >> np.repeat([1, 0], 8)[:, None]) & 1)
        outcomes = target[:, (truth[..., site] < 0).astype(int)]
        for level in range(9):
            out[ctx, :, level] += outcomes[:, tick[..., site] == level].sum(1)
    return out.reshape(256, 9)


def optimize(a, margin, edge, size, mass, choice):
    """Validate witnesses and solve from the largest margin downward."""
    n = len(a)
    eq(choice.shape, (3, n))
    if choice.dtype.kind not in "iu" or (choice >= size).any() or (choice < 0).any():
        raise ValueError("Weight index out of range")
    if not np.isin(choice[0], (0, size - 1)).all():
        raise AssertionError("Threshold has an interior weight")
    # Reconstruct both yes/no answers directly at every grid point.
    weights = np.arange(size)
    suffix = np.zeros(size, np.int64)
    threshold = best = free = 0
    actual = np.zeros(3, np.int64)
    last = np.full(2, size - 1)
    for score in np.unique(margin)[::-1]:
        group = np.flatnonzero(margin == score)
        weight = choice[:2, group]
        if (weight != weight[:, :1]).any() or (weight[:, 0] > last).any():
            raise AssertionError("Nonmonotone or inconsistent tied weight")
        last = weight[:, 0]
        block = np.zeros(size, np.int64)
        for i in group:
            yes = (weights >= edge[:, i, :, None]) ^ (a[i] > 0)
            gain = mass[i] @ (yes[0].astype(np.int8) - yes[1])
            free += int(gain.max())
            actual += gain[choice[:, i]]
            block += gain
        threshold += int(block[-1])
        best = max(best, threshold)
        suffix = np.maximum.accumulate((block + suffix)[::-1])[::-1]
    result = np.array([best, suffix[0], free])
    eq(actual, result)
    return result


def report():
    import rtm_repair_memodaygradecap_paths as m

    paths, s = map(m.read, (9533, 9534))
    check_source(paths)
    index = early.read(9518)["index"]
    mass = np.stack(
        [
            signed_mass(
                index,
                early.read(9519)["truth"],
                early.read(9524)["tick"][0, 0, :, :, 1],
            ),
            signed_mass(
                index, graded.read(9528)["truth"], graded.read(9531)["tick"][:, :, 1, 0]
            ),
        ]
    )
    eq(s["mass"], mass)
    eq(s["choice"].shape, (2, 2, 3, 256))
    results = np.empty((2, 2, 3), np.int64)
    sizes = []
    for i, name in enumerate(("q_grid", "g_grid")):
        a, delta, edge = (paths[k][i] for k in ("a", "delta", "edge"))
        size = check_grid(a, delta, edge, paths[name])
        sizes.append(size)
        for j in range(2):
            results[i, j] = optimize(
                a, paths["margin"][i], edge, size, mass[j], s["choice"][i, j]
            )
    eq(s["numerator"], results)
    eq(s["upper"], results / 1024)
    eq(s["excluded"], results[..., 1] < 8192)
    return {
        "run": 9535,
        "registration": m.REG,
        "sources": [
            m.PINS[k]
            for k in (9486, 9518, 9519, 9521, 9522, 9523, 9524, 9528, 9531, 9533, 9534)
        ],
        "layout": "Exact signs at the roots and adjacent intervals, independently counted target mass, suffix maxima and feasible choices. Exclusion concerns monotone relevance calibration on this sample.",
    }, {
        "reproduced": np.asarray(True),
        "size": np.asarray(sizes),
        "upper": results / 1024,
        "excluded": results[..., 1] < 8192,
    }


if __name__ == "__main__":
    import rtm_repair_memodaygradecap_paths as m

    m.io.save(m.file(9535, "verify"), *report())
