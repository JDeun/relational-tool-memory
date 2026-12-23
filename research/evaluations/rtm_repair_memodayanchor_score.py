"""R8530. Compare role-swapped text features on the same orders and notices."""

import numpy as np
import rtm_repair_memodayanchor_data as data
from rtm_repair_memodayanchor_text import bank
from rtm_repair_memodaycontext_score import CONTRASTS, DENOMINATORS, METRICS, _gaps

PATHS = data.PATHS
SEED = 853003
SHUFFLE = 852503


def _rows(prompts, canonical):
    """Locate the exception and normal policy for each requested destination."""
    expected = np.asarray(canonical)
    if expected.shape != (256,) or len(set(canonical)) != 256:
        raise ValueError("Expected 256 unique test prompts")
    order = np.random.default_rng(SHUFFLE).permutation(256)
    np.testing.assert_array_equal(prompts, expected[order])
    shown = order.argsort().reshape(32, 2, 2, 2)
    destination = np.arange(2)[:, None]
    return shown[:, :, destination ^ np.arange(2), destination]


def _differences(totals):
    # Input axes after any bootstrap dimension are path, model, metric and arm.
    internal = np.moveaxis(totals[..., 0], -3, -1)
    denom = 3 * np.array(DENOMINATORS[:2])[:, None]
    return _gaps(totals), (internal[..., 2:] - internal[..., :2]) / denom


def _intervals(cells):
    """Cross the sampled family and order multiplicities for every path at once."""
    draws = np.random.default_rng(SEED).integers(32, size=(4096, 2, 32))
    weights = np.zeros((4096, 2, 32), dtype=np.float64)
    np.add.at(
        weights, (np.arange(4096)[:, None, None], np.arange(2)[:, None], draws), 1
    )
    flat = cells.reshape(-1, 32 * 32).astype(np.float64)
    sampled = np.empty((len(draws), *cells.shape[:-2]))
    for start in range(0, len(draws), 512):
        ix = slice(start, start + 512)
        crossed = weights[ix, 0, :, None] * weights[ix, 1, None, :]
        sampled[ix] = (crossed.reshape(-1, 1024) @ flat.T).reshape(sampled[ix].shape)
    return tuple(
        np.moveaxis(np.quantile(gaps, (0.025, 0.975), axis=0), 0, -1)
        for gaps in _differences(sampled)
    )


def grade(prediction, candidates, rows):
    """Score blind text paths after all decisions for all orders are fixed."""
    prediction, candidates, rows = map(np.asarray, (prediction, candidates, rows))
    if (
        prediction.shape != (3, 2, 3, 13, 256, 32)
        or candidates.shape != (32, 2)
        or any(
            x.dtype.kind not in "iu" or (x < 0).any() or (x > 7).any()
            for x in (prediction, candidates)
        )
        or (candidates[:, 0] == candidates[:, 1]).any()
    ):
        raise ValueError("Expected three paths with valid days and distinct candidates")
    if (
        rows.shape != (32, 2, 2, 2)
        or rows.dtype.kind not in "iu"
        or not np.array_equal(np.sort(rows.ravel()), np.arange(256))
    ):
        raise ValueError(
            "Expected one prompt per family, language, destination and policy"
        )
    target = np.empty((256, 32), dtype=np.int64)
    target[rows] = candidates.T
    trust = prediction[..., rows[..., 0], :] == candidates[:, 0]
    ignore = prediction[..., rows[..., 1], :] == candidates[:, 1]
    # Path, model, seed, metric, arm, family, language, destination, order.
    hits = np.stack(
        (trust & ignore, trust.astype(np.uint8) + ignore, trust, ignore), axis=3
    )
    counts = hits.sum(axis=(5, 6, 7, 8), dtype=np.int64)
    denom = 3 * np.array(DENOMINATORS)[:, None]
    rate = counts.sum(axis=2) / denom
    language = hits.sum(axis=(2, 5, 7, 8)).transpose(0, 1, 4, 2, 3) / (denom // 2)
    cells = hits[:, :, :, :2].sum(axis=(2, 6, 7), dtype=np.int64)
    delta, between = _differences(cells.sum(axis=(-2, -1)))
    interval, paired = _intervals(cells)
    passed = (delta >= 0.02) & (interval[..., 0] > 0)
    thresholds = np.array([[0.10, 0.02], [0.05, 0.02]])
    path_passed = (between >= thresholds) & (paired[..., 0] > 0)
    return {
        "rows": rows,
        "target": target,
        "counts": counts,
        "rate": rate,
        "byLang": language,
        "delta": delta,
        "interval": interval,
        "passed": passed,
        "internal": passed.all(axis=(-2, -1)),
        "pathDelta": between,
        "pathInterval": paired,
        "pathPassed": path_passed,
        "improved": path_passed[..., 0].all(axis=1),
        "additional": path_passed.all(axis=(1, 2)),
    }


def report():
    frozen = data.read(8529)
    panel, orders = data.read(8525), data.read(8526)
    rows = _rows(panel["prompts"], bank("test"))
    return {
        "run": 8530,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8525, 8526, 8529)],
        "models": data.MODELS,
        "arms": data.ARMS,
        "paths": PATHS,
        "seeds": data.SEEDS,
        "bootstrap": SEED,
        "metrics": METRICS,
        "denominators": DENOMINATORS,
        "contrasts": CONTRASTS,
        "pathContrasts": PATHS[:2],
        "layout": (
            "Rows and shuffled target days are shared. Counts use path, model, "
            "seed, metric and arm. Rates pool seeds. ByLang adds English and "
            "Korean after model. Within-path differences subtract each reader "
            "from internal on paired and overall accuracy. Path differences "
            "subtract raw and marked from contrast for internal by model and "
            "metric. All comparisons share 4096 crossed family and order draws "
            "with the best direct reader reselected per draw, metric and path."
        ),
        "gates": (
            "Improved requires paired and overall gains of 0.10 and 0.05 over raw. "
            "Additional also requires 0.02 on each over marked. Internal requires "
            "0.02 on each of ten contrasts within a path. Each requires positive "
            "lower bounds. The primary internal test is on the contrast path. "
            "Both models must pass. Native and restoration checks are separate."
        ),
    }, grade(frozen["prediction"], orders["test"], rows)


if __name__ == "__main__":
    data.io.save(data.file(8530, "score"), *report())
