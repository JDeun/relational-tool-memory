"""R8544. Compare attention and scalar memory readers under paired policy changes."""

import numpy as np
from rtm_repair_memodaycontext_score import DENOMINATORS, METRICS

SEED = 854403
SHUFFLE = 853903
CONTRASTS = (
    "internal",
    "headExternal",
    "bestDirect",
    "off",
    "noEpisodeKV",
    "noRelationKV",
    "swapValues",
    "equalKeys",
    "halfPrior",
)


def _rows(prompts, canonical):
    """Index prompts by family, language, destination, then trust or ignore."""
    expected = np.asarray(canonical)
    if expected.shape != (256,) or len(set(canonical)) != 256:
        raise ValueError("Expected 256 distinct policy prompts")
    order = np.random.default_rng(SHUFFLE).permutation(256)
    np.testing.assert_array_equal(prompts, expected[order])
    shown = order.argsort().reshape(32, 2, 2, 2)
    destination = np.arange(2)[:, None]
    return shown[:, :, destination ^ np.arange(2), destination]


def _differences(totals):
    """Reselect the strongest direct reader after pooling seeds and paired cells."""
    scalar = totals[..., 2:9].max(axis=-1)
    best = np.maximum(scalar, np.maximum(totals[..., 15], totals[..., 21]))
    rivals = np.stack(
        (
            totals[..., 0],
            totals[..., 14],
            best,
            totals[..., 9],
            totals[..., 16],
            totals[..., 17],
            totals[..., 19],
            totals[..., 20],
            totals[..., 22],
        ),
        axis=-1,
    )
    denom = 3 * np.array(DENOMINATORS[:2])
    main = (totals[..., 13:14] - rivals) / denom[:, None]
    return main, (totals[..., 0] - scalar) / denom


def _intervals(cells):
    """Resample families and orders independently using one draw for every reader."""
    draws = np.random.default_rng(SEED).integers(32, size=(4096, 2, 32))
    weights = np.zeros((4096, 2, 32), dtype=np.float64)
    np.add.at(
        weights, (np.arange(4096)[:, None, None], np.arange(2)[:, None], draws), 1
    )
    flat = cells.reshape(-1, 1024).astype(np.float64)
    sampled = np.empty((len(draws), *cells.shape[:-2]))
    for start in range(0, len(draws), 512):
        ix = slice(start, start + 512)
        crossed = weights[ix, 0, :, None] * weights[ix, 1, None, :]
        sampled[ix] = (crossed.reshape(-1, 1024) @ flat.T).reshape(sampled[ix].shape)
    return tuple(
        np.moveaxis(np.quantile(gap, (0.025, 0.975), axis=0), 0, -1)
        for gap in _differences(sampled)
    )


def grade(prediction, candidates, rows):
    """Score all arms. Swapping whole key-value pairs is diagnostic only."""
    prediction, candidates, rows = map(np.asarray, (prediction, candidates, rows))
    if (
        prediction.shape != (2, 3, 23, 256, 32)
        or candidates.shape != (32, 2)
        or any(
            x.dtype.kind not in "iu" or (x < 0).any() or (x > 7).any()
            for x in (prediction, candidates)
        )
        or (candidates[:, 0] == candidates[:, 1]).any()
    ):
        raise ValueError("Expected valid day predictions and two distinct candidates")
    if (
        rows.shape != (32, 2, 2, 2)
        or rows.dtype.kind not in "iu"
        or not np.array_equal(np.sort(rows.ravel()), np.arange(256))
    ):
        raise ValueError("Expected each displayed prompt exactly once")
    target = np.empty((256, 32), dtype=np.int64)
    target[rows] = candidates.T
    trust = prediction[..., rows[..., 0], :] == candidates[:, 0]
    ignore = prediction[..., rows[..., 1], :] == candidates[:, 1]
    # Model, seed, metric, reader, family, language, destination, order.
    hits = np.stack(
        (trust & ignore, trust.astype(np.uint8) + ignore, trust, ignore), axis=2
    )
    counts = hits.sum(axis=(4, 5, 6, 7), dtype=np.int64)
    denom = 3 * np.array(DENOMINATORS)[:, None]
    rate = counts.sum(axis=1) / denom
    language = hits.sum(axis=(1, 4, 6, 7)).transpose(0, 3, 1, 2) / (denom // 2)
    cells = hits[:, :, :2].sum(axis=(1, 5, 6), dtype=np.int64)
    delta, scalar = _differences(cells.sum(axis=(-2, -1)))
    interval, bounds = _intervals(cells)
    passed = (delta >= 0.02) & (interval[..., 0] > 0)
    return {
        "rows": rows,
        "target": target,
        "counts": counts,
        "rate": rate,
        "byLang": language,
        "delta": delta,
        "interval": interval,
        "passed": passed,
        "internal": passed.all(axis=(1, 2)),
        "scalarDelta": scalar,
        "scalarInterval": bounds,
    }


def report():
    import rtm_repair_memodaykeys_data as data
    from rtm_repair_memodaykeys_text import bank

    frozen = data.read(8543)
    panel, orders = data.read(8539), data.read(8540)
    rows = _rows(panel["prompts"], bank("test"))
    return {
        "run": 8544,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8539, 8540, 8543)],
        "models": data.MODELS,
        "arms": data.ARMS,
        "seeds": data.SEEDS,
        "bootstrap": SEED,
        "metrics": METRICS,
        "denominators": DENOMINATORS,
        "contrasts": CONTRASTS,
        "layout": (
            "Rows cross family, language, destination and policy. Target days are "
            "in displayed order. Counts use model, seed, metric and arm. Rates "
            "pool seeds. ByLang puts English and Korean after model. Paired needs "
            "both policies correct. Trust and ignore give accuracy by applicable "
            "source. Main gaps subtract each control from attention on paired and "
            "overall rates. The best direct arm is reselected from 2 through 8 "
            "plus 15 and 21 per model and metric for 4096 crossed draws of families "
            "and orders. Scalar gaps compare arm 0 against the best of 2 through 8."
        ),
        "gates": (
            "All eighteen main gaps on each backbone must reach 0.02 with positive "
            "lower bounds. Scalar gaps are descriptive. Native hook and recovery "
            "checks are evaluated separately."
        ),
    }, grade(frozen["prediction"], orders["test"], rows)


if __name__ == "__main__":
    import rtm_repair_memodaykeys_data as data

    data.io.save(data.file(8544, "score"), *report())
