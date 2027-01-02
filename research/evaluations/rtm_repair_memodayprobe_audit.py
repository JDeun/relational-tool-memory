"""R8650. Independently replay the ranked probes and subsequent date writes."""

import numpy as np


def _two(priority):
    """Count candidates preceding each arrival under a stable ascending order."""
    rows = priority.reshape(-1, 8)
    mine, other = rows[:, :, None], rows[:, None, :]
    position = np.arange(8)
    earlier = position[None, :] < position[:, None]
    beats = (other < mine) | ((other == mine) & earlier)
    return (beats.sum(axis=2) < 2).reshape(512)


def _receipts(perm, masks, service):
    """Check the diagnostic catalogue, including the absence of unbought replies."""
    rng = np.random.default_rng(864802)
    days = np.stack([rng.choice(8, 2, replace=False) for _ in range(256)])
    offers = days[perm // 2]
    np.testing.assert_array_equal(service["candidates"], offers, strict=True)
    np.testing.assert_array_equal(
        service["calls"], np.asarray(2 * 3 * 6 * 64 * 2, dtype=np.int64), strict=True
    )
    observed = np.asarray(service["observed"])
    row = np.nonzero(masks)[-1]
    # Within each 8-row policy grid the innermost axis is the destination.
    rule = np.array([0, 0, 0, 1, 1, 0, 1, 1])[perm[row] % 8]
    expected = np.full(masks.shape, -1, dtype=np.int64)
    expected[masks] = offers[row, rule]
    np.testing.assert_array_equal(observed, expected, strict=True)
    return observed == offers[:, 1]


def check(raws, ep, perm, masks, service):
    """Recompute probe decisions and predictions in shuffled arrival order."""
    perm, masks, pairs = map(np.asarray, (perm, masks, ep["test"]))
    if (
        len(raws) != 2
        or perm.dtype.kind not in "iu"
        or not np.array_equal(np.sort(perm, axis=None), np.arange(512))
        or perm.shape != (512,)
        or masks.shape != (2, 3, 6, 512)
        or masks.dtype != bool
        or pairs.shape != (32, 2)
        or pairs.dtype != np.int64
        or (pairs[:, 0] == pairs[:, 1]).any()
        or pairs.min() < 0
        or pairs.max() > 7
    ):
        raise ValueError(
            "Expected six probe masks, a permutation and distinct day pairs"
        )
    second = _receipts(perm.astype(np.int64), masks, service)
    random = _two(np.random.default_rng(864803).random(512))
    predictions = np.empty((2, 3, 7, 512, 32), dtype=np.int64)
    for model, raw in enumerate(raws):
        for field, shape in (
            ("u", (512, 2)),
            ("v", (512, 2)),
            ("prior", (3, 512)),
            ("margin", (3, 512)),
            ("values", (3, 512, 8, 8)),
        ):
            x = raw[field]
            if x.shape != shape or x.dtype.kind != "f" or not np.isfinite(x).all():
                raise ValueError(f"Invalid {field} trace")
        z = raw["u"][:, 0] + raw["v"][:, 0]
        direct = _two(abs(z))
        for seed, score in enumerate(raw["margin"]):
            internal = _two(abs(score))
            agree = (score < 0) == (raw["prior"][seed] < 0)
            ranked = np.stack((internal, direct, random, _two(agree), direct, internal))
            np.testing.assert_array_equal(ranked, masks[model, seed], strict=True)
            writer = raw["values"][seed].argmax(axis=-1)
            for arm in range(7):
                source = (z if arm in (4, 5) else score) < 0
                if arm != 6:
                    source = np.where(ranked[arm], second[model, seed, arm], source)
                chosen = np.where(source[:, None], pairs[:, 1], pairs[:, 0])
                if arm not in (4, 5):
                    chosen = np.take_along_axis(writer, chosen, axis=1)
                predictions[model, seed, arm] = chosen
    return predictions
