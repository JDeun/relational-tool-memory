"""R8523. Score policy reversals with the same order, destination and language."""

import numpy as np
import rtm_repair_memodaycontext_data as data
from rtm_repair_memodaycontext_text import bank

SEED = 852303
METRICS = ("paired", "overall", "trust", "ignore")
DENOMINATORS = (4096, 8192, 4096, 4096)
CONTRASTS = ("external", "bestDirect", "off", "noEpisode", "noRelation")


def _rows(prompts, canonical):
    """Index displayed prompts by family, language, destination, required source."""
    expected = np.asarray(canonical)
    if expected.shape != (256,) or len(set(canonical)) != 256:
        raise ValueError("Expected 256 distinct test prompts")
    shuffle = np.random.default_rng(851803).permutation(256)
    np.testing.assert_array_equal(prompts, expected[shuffle])
    # In the original bank the role permutation is the destination whose
    # agreement survives. Flip it for the second request to that destination.
    shown = shuffle.argsort().reshape(32, 2, 2, 2)
    destination = np.arange(2)[:, None]
    return shown[:, :, destination ^ np.arange(2), destination]


def _gaps(totals):
    """Resolve the best direct reader independently for each metric and draw."""
    best = totals[..., 2:9].max(axis=-1)
    rivals = np.stack(
        (totals[..., 1], best, totals[..., 9], totals[..., 10], totals[..., 11]),
        axis=-1,
    )
    return (totals[..., :1] - rivals) / (3 * np.array(DENOMINATORS[:2])[:, None])


def _bootstrap(cells):
    """Keep both policies, languages, destinations and seeds in each crossed cell."""
    draws = np.random.default_rng(SEED).integers(32, size=(4096, 2, 32))
    weights = np.zeros((4096, 2, 32), dtype=np.float64)
    np.add.at(
        weights, (np.arange(4096)[:, None, None], np.arange(2)[:, None], draws), 1
    )
    flat = cells.reshape(-1, 32 * 32).astype(np.float64)
    sample = np.empty((4096, *cells.shape[:3]))
    for start in range(0, len(draws), 512):
        rows = slice(start, start + 512)
        multiplicity = weights[rows, 0, :, None] * weights[rows, 1, None, :]
        sample[rows] = (multiplicity.reshape(512, -1) @ flat.T).reshape(
            sample[rows].shape
        )
    return np.moveaxis(np.quantile(_gaps(sample), (0.025, 0.975), axis=0), 0, -1)


def grade(prediction, candidates, rows):
    """Evaluate three seeds on each of 32 families crossed with 32 order histories."""
    prediction, candidates, rows = map(np.asarray, (prediction, candidates, rows))
    if (
        prediction.shape != (2, 3, 13, 256, 32)
        or candidates.shape != (32, 2)
        or any(
            x.dtype.kind not in "iu" or (x < 0).any() or (x > 7).any()
            for x in (prediction, candidates)
        )
        or (candidates[:, 0] == candidates[:, 1]).any()
    ):
        raise ValueError(
            "Expected distinct exception and normal days and valid predictions"
        )
    if (
        rows.shape != (32, 2, 2, 2)
        or rows.dtype.kind not in "iu"
        or not np.array_equal(np.sort(rows.ravel()), np.arange(256))
    ):
        raise ValueError("Expected one prompt in each policy cell")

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
    delta = _gaps(cells.sum(axis=(-2, -1)))
    interval = _bootstrap(cells)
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
    }


def report():
    frozen = data.read(8522)
    panel, orders = data.read(8518), data.read(8519)
    rows = _rows(panel["prompts"], bank("test"))
    return {
        "run": 8523,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8518, 8519, 8522)],
        "models": data.MODELS,
        "arms": data.ARMS,
        "seeds": data.SEEDS,
        "bootstrap": SEED,
        "metrics": METRICS,
        "denominators": DENOMINATORS,
        "contrasts": CONTRASTS,
        "layout": (
            "Rows map family, language, destination and policy to shuffled prompt index. "
            "Policy order is exception then standard. Target is in displayed order. "
            "Counts use model, seed, metric and arm. Rates pool seeds. ByLang places "
            "English and Korean after model. Paired requires both answers correct. "
            "Trust and ignore are accuracy when the individual agreement applies "
            "and when it does not. Gaps subtract the rival from internal for paired "
            "and overall rates. Intervals resample 32 families and 32 orders independently "
            "4096 times and reselect the best of arms 2 through 8 in each draw."
        ),
        "gates": (
            "Internal checks performance per model only. Both models must clear "
            "all contrasts on both metrics at 0.02 with positive lower bounds. "
            "Intervention and restoration checks are separate."
        ),
    }, grade(frozen["prediction"], orders["test"], rows)


if __name__ == "__main__":
    data.io.save(data.file(8523, "score"), *report())
