"""Independent scenario and interval averages for R6250–53."""

import numpy as np


def assess(x, rate, lo, hi):
    """Return six cost and purchase averages, keeping seed, model and reader axes."""
    x, rate = np.asarray(x, dtype=float), np.asarray(rate, dtype=float)
    if (
        x.shape != (8, 64, 3, 2, 2, 11)
        or rate.shape != (8, 64, 3)
        or any(not isinstance(i, (int, np.integer)) for i in (lo, hi))
        or not (0 <= lo <= hi - 8 and hi <= 56)
        or any(not ((a >= -1e-10) & (a <= 1 + 1e-10)).all() for a in (x, rate))
    ):
        raise ValueError("Invalid costs, purchase rates or comparison interval")

    quota = rate.reshape(8, 16, 4, 3).sum(axis=2)
    if not np.allclose(quota, 1, rtol=0, atol=1e-10):
        raise ValueError("Expected one inspection per tool per four requests")
    masks = np.zeros((6, 8, 64, 3), dtype=bool)
    masks[0, :2] = True
    masks[1, 2:] = True
    for scenario in range(2, 8):
        affected = scenario // 2 - 1
        for tool in range(3):
            if tool == affected:
                continue
            for values in (x, rate):
                if not np.allclose(
                    values[scenario, :, tool],
                    values[scenario % 2, :, tool],
                    atol=1e-10,
                    rtol=0,
                ):
                    raise ValueError(
                        "An unaffected tool changed cost or inspection rate"
                    )
        masks[2, scenario, lo:hi, affected] = True
        masks[3, scenario, hi : hi + 8, affected] = True
        masks[4, scenario, lo : lo + 8, affected] = True
        masks[5, scenario, hi:, affected] = True

    costs = np.stack([x[keep].mean(axis=0) for keep in masks])
    rates = np.array([rate[keep].mean() for keep in masks])
    return costs, rates
