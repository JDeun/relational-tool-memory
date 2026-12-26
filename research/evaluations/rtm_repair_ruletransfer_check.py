"""R7368. Independently choose direct controls and replay both transfer directions."""

from math import fsum

import numpy as np

_EPS = 1e-12
_DIRECT = range(6, 251)


def _mean(row):
    return fsum(row) / len(row)


def _choose(source):
    """Rank methods after averaging the environments within each operation."""
    average = {m: _mean(source[:, m]) for m in _DIRECT}
    best = max(average.values())
    short = [
        [best - average[m] <= allowance + _EPS for m in _DIRECT]
        for allowance in (0, 0.005, 0.01)
    ]
    winner = next(m for m in _DIRECT if best - average[m] <= _EPS)
    optimum = [max(row[6:]) for row in source]
    regret = {
        m: max(high - value for high, value in zip(optimum, source[:, m], strict=True))
        for m in _DIRECT
    }
    minimum = min(regret.values())
    eligible = [m for m in _DIRECT if regret[m] <= minimum + _EPS]
    tie = max(average[m] for m in eligible)
    minimax = next(m for m in eligible if tie - average[m] <= _EPS)
    return (winner, minimax), np.asarray(short)


def verify(groups, f, results):
    """Validate source-only selections, then apply them to the opposite panel."""
    groups = np.asarray(groups)
    if (
        groups.shape != (2, 2, 12, 8, 251)
        or groups.dtype.kind not in "fiu"
        or not ((groups >= -_EPS) & (groups <= 1 + _EPS)).all()
    ):
        raise ValueError("Invalid expected credits")
    for record, key, shape, kinds in (
        (f, "choice", (2, 2, 2), "iu"),
        (f, "short", (2, 2, 3, 245), "b"),
        (results, "gap", (2, 2, 2, 9), "f"),
        (results, "passed", (2, 2, 2), "b"),
        (results, "bounds", (2, 2, 3, 4), "f"),
    ):
        value = np.asarray(record[key])
        if value.shape != shape or value.dtype.kind not in kinds:
            raise ValueError(f"Invalid {key} layout")
    by_tool = groups.astype(float).mean(axis=2)
    for source, model in np.ndindex(2, 2):
        choice, short = _choose(by_tool[source, model])
        np.testing.assert_array_equal(f["choice"][source, model], choice)
        np.testing.assert_array_equal(f["short"][source, model], short)
        target = by_tool[1 - source, model]
        internal = _mean(target[:, 3])
        for i, method in enumerate(choice):
            delta = target[:, 3] - target[:, method]
            gaps = [_mean(delta)] + [_mean(np.delete(delta, g)) for g in range(8)]
            passed = gaps[0] >= 0.01 - _EPS and min(gaps[1:]) > _EPS
            np.testing.assert_allclose(
                results["gap"][source, model, i], gaps, rtol=0, atol=_EPS
            )
            np.testing.assert_equal(results["passed"][source, model, i], passed)
        for j, mask in enumerate(short):
            scores = [
                _mean(target[:, m])
                for m, keep in zip(_DIRECT, mask, strict=True)
                if keep
            ]
            bounds = (
                min(scores),
                max(scores),
                len(scores),
                sum(x >= internal - _EPS for x in scores),
            )
            np.testing.assert_allclose(
                results["bounds"][source, model, j], bounds, atol=_EPS, rtol=0
            )
