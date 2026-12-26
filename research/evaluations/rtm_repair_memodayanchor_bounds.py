"""Observed advantage ceilings versus direct extraction of the very same gate."""

import numpy as np
import rtm_repair_memodayanchor_data as data


def bounds(pred, rows, target):
    """Count changed decisions and pairs, irrespective of the labels."""
    a, b = pred[:, :, 0], pred[:, :, 4]
    if (
        a.shape != (2, 3, 256, 32)
        or target.shape != (256, 32)
        or rows.shape != (32, 2, 2, 2)
    ):
        raise ValueError("Expected both backbones and paired policies")
    if not np.array_equal(np.sort(rows.ravel()), np.arange(256)):
        raise ValueError("Incomplete pairing")
    changed = a != b
    n = len(target) * target.shape[-1] * 3
    individual = changed.sum((1, 2, 3))
    paired = (
        (changed[:, :, rows[..., 0], :] | changed[:, :, rows[..., 1], :])
        .reshape(2, -1)
        .sum(1)
    )
    hit = a == target
    ref = b == target
    gain = hit.sum((1, 2, 3)).astype(int) - ref.sum((1, 2, 3))

    def both(x):
        return (
            (x[:, :, rows[..., 0], :] & x[:, :, rows[..., 1], :]).reshape(2, -1).sum(1)
        )

    pair_gain = both(hit) - both(ref)
    if (np.abs(gain) > individual).any() or (np.abs(pair_gain) > paired).any():
        raise AssertionError("A decision changed without a disagreement")
    return np.stack(
        (individual / n, 2 * paired / n, gain / n, 2 * pair_gain / n), axis=1
    )


def main():
    grade = data.read(8530)
    z = bounds(data.read(8529)["prediction"][2], grade["rows"], grade["target"])
    for name, row in zip(data.MODELS, z, strict=True):
        print(
            name,
            "overall and pair bounds, overall and pair gains (pp)",
            np.round(100 * row, 4),
        )


if __name__ == "__main__":
    main()
