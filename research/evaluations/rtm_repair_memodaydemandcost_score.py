"""R9176. Demand-weighted decision quality and cost of an optional ninth read."""

import numpy as np
import rtm_repair_memodaydemandcost_measure as d

SEED = 917605


def _outcomes(raw, ref, labels):
    """Average 64 complementary maps, retaining layout, regime and strategy."""
    signs = ref["direction"][0]
    pred = ref["pred"][0, [0, 4]]
    if (
        labels.shape != (64, 4)
        or not np.isin(labels, (0, 1)).all()
        or signs.shape != (2, 64)
        or not np.isin(signs, (-1, 1)).all()
        or not np.array_equal(signs[0], -signs[1])
        or pred.shape != (2, 2, 64, 4)
        or not np.isin(pred, (0, 1)).all()
    ):
        raise ValueError("Expected binary reports and opposite tenant directions")
    change, decision = raw["change"], raw["decision"]
    weights = raw["weight"].astype(float) / 2
    if (
        change.shape != (64, 4, 64, 32)
        or decision.shape != (64, 4, 64, 4, 32)
        or not np.isin(change, (0, 1)).all()
        or not np.isin(decision, (0, 1)).all()
        or weights.shape != (64, 32)
        or np.any(weights <= 0)
        or np.any(weights.sum(axis=1) != 32)
    ):
        raise ValueError("Invalid 32-site decisions, maps or demand weights")

    truth = (signs[..., None] > 0) == labels
    known = (pred == truth).reshape(2, 2, 32, 8).sum(axis=(1, 3))
    missed = (decision != change[..., None, :]).mean(axis=2)
    weighted = weights[:, None, None, :] * missed
    # For each site, using the wrong direction exchanges the two measured
    # responses against opposite targets. Its hit count becomes 16 - known.
    hits = (weights @ known.T)[:, None, None, :] + weighted @ (16 - 2 * known).T
    return weighted.sum(axis=-1), hits


def _contrasts(summary):
    # Each layout has equal map counts. Dividing pooled means gives the
    # ratio of totals, preserving correlations between costs and read counts.
    cost = summary[..., :, 3]
    differences = cost[..., :2] - cost[..., 3:4]
    usage = summary[..., [0, 6, 7]]
    savings = 1 - usage[..., 3, :] / usage[..., 1, :]
    return np.concatenate((differences, savings), axis=-1)


def grade(raw, ref, labels):
    counts = raw["counts"]
    times = np.stack([raw["wall"], raw["cpu"]], axis=-1)
    if (
        counts.shape != (64, 4, 64, 4)
        or not np.isin(counts, (8, 9)).all()
        or np.any(counts[..., :3] != [8, 9, 9])
        or times.shape != (*counts.shape, 2)
        or not np.isfinite(times).all()
        or np.any(times <= 0)
    ):
        raise ValueError("Expected valid eight- or nine-site reads and positive times")
    errors, hits = _outcomes(raw, ref, labels)
    sites = counts.mean(axis=2)
    calls = sites - 5  # 3+3+2 sites in three SQL calls, then possibly one more.
    cost = errors + 0.5 * (sites - 8)
    micros = times.astype(float) / 1000
    p50, p95 = np.quantile(micros[:, :3], [0.5, 0.95], axis=(0, 1, 2))
    summary = np.concatenate(
        [
            np.stack([calls, sites, errors, cost], axis=-1),
            hits,
            micros.mean(axis=2),
        ],
        axis=-1,
    )
    layouts = summary[:, :3].mean(axis=1)
    primary = layouts.mean(axis=0)
    point = _contrasts(primary)
    draws = np.random.default_rng(SEED).integers(64, size=(4096, 64))
    # All maps, conditions, clocks and strategies stay paired within a layout.
    resampled = np.stack([layouts[row].mean(axis=0) for row in draws])
    ci = np.quantile(_contrasts(resampled), [0.025, 0.975], axis=0).T
    passed = (
        np.all(point >= 0.05)
        and np.all(ci[[0, 1, 3, 4], 0] > 0)
        and p95[3, 0] <= 1.05 * p95[1, 0]
        and np.all(primary[3, 4:6] >= primary[1, 4:6] - 1)
    )
    return {
        "primary": primary,
        "twoExceptions": summary[:, 3].mean(axis=0),
        "p50": p50,
        "p95": p95,
        "point": point,
        "ci": ci,
        "passed": np.asarray(passed),
    }


def report():
    return {
        "run": 9176,
        "registration": d.REG,
        "sources": [d.PINS[n] for n in (9155, 9159, 9175)],
        "seed": SEED,
        "policies": d.ARMS,
        "layout": (
            "Rows follow policy order. Means of SQL calls, sites read, weighted "
            "errors out of 32, errors plus 0.5 per extra site, internal and direct "
            "16 hits out of 512, wall and CPU microseconds. Primary pools the first "
            "three regimes. Wall and CPU percentiles use primary maps only. "
            "Contrasts give cost reductions vs stop and weighted, then fractional "
            "SQL, wall and CPU savings vs weighted. Intervals resample 64 layouts."
        ),
    }, grade(d.read(9175), d.source.read(9159), d.source.labels())


if __name__ == "__main__":
    d.io.save(d.file(9176, "score"), *report())
