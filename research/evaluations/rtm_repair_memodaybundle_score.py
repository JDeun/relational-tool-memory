"""R9190. Separate the value of bundling from reallocating the loss budget."""

import numpy as np
import rtm_repair_memodaybundle_data as d

SEED = 919005


def _known(ref, labels, direct):
    """Clean joint hit counts per site for the internal and direct readers."""
    signs = ref["direction"][0]
    pred = ref["pred"][0, [0, direct]]
    if (
        signs.shape != (2, 64)
        or not np.isin(signs, (-1, 1)).all()
        or not np.array_equal(signs[0], -signs[1])
        or labels.shape != (64, 4)
        or not np.isin(labels, (0, 1)).all()
        or pred.shape != (2, 2, 64, 4)
        or not np.isin(pred, (0, 1)).all()
    ):
        raise ValueError("Expected opposite tenant rules and binary predictions")
    target = (signs[..., None] > 0) == labels
    return (pred == target).reshape(2, 2, 32, 8).sum(axis=(1, 3))


def _contrasts(summary):
    # Divide pooled totals via their equal-sized means. Never average ratios.
    usage = summary[..., [0, 8, 9]]
    bundle = 1 - usage[..., 2, :] / usage[..., 1, :]
    target = 1 - usage[..., 4, :] / usage[..., 2, :]
    cost = summary[..., 3]
    return np.concatenate((bundle, target, cost[..., [0, 2]] - cost[..., 4:5]), axis=-1)


def grade(raw, old, old_labels, new, new_labels):
    shape = (64, 4, 64, 5)
    counts, calls = raw["counts"], raw["calls"]
    if (
        counts.shape != shape
        or calls.shape != shape
        or not np.isin(counts, (8, 9)).all()
        or not np.isin(calls, (3, 4)).all()
        or np.any(counts[..., :3] != [8, 9, 9])
        or np.any(calls[..., :2] != [3, 4])
        or np.any((counts == 8) & (calls != 3))
    ):
        raise ValueError("Invalid SQL call or site counts")
    change, decision = raw["change"], raw["decision"]
    weights = raw["weight"].astype(float) / 2
    if (
        change.shape != (64, 4, 64, 32)
        or decision.shape != (*shape, 32)
        or not np.isin(change, (0, 1)).all()
        or not np.isin(decision, (0, 1)).all()
        or weights.shape != (64, 32)
        or np.any(weights <= 0)
        or np.any(weights.sum(axis=1) != 32)
    ):
        raise ValueError("Invalid site maps, decisions or demand normalization")
    identical = all(
        np.array_equal(raw[key][..., 1, :], raw[key][..., 2, :])
        for key in ("sites", "bits", "decision")
    )
    # At a misclassified site the two measured actions swap tenants, taking
    # the correct count from known to 16 - known across eight bilingual reports.
    known = np.vstack((_known(old, old_labels, 4), _known(new, new_labels, 5)))
    missed = (decision != change[..., None, :]).mean(axis=2)
    weighted = missed * weights[:, None, None, :]
    errors = weighted.sum(axis=-1)
    hits = (weights @ known.T)[:, None, None, :] + weighted @ (16 - 2 * known).T
    sites = counts.mean(axis=2)
    cost = errors + 0.5 * (sites - 8)

    us = np.stack([raw["wall"], raw["cpu"]], axis=-1) / 1000
    if us.shape != (*shape, 2) or not np.isfinite(us).all() or np.any(us <= 0):
        raise ValueError("Expected positive wall and CPU times")
    p50, p95 = np.quantile(us[:, :3], [0.5, 0.95], axis=(0, 1, 2))
    summary = np.concatenate(
        [
            np.stack([calls.mean(axis=2), sites, errors, cost], axis=-1),
            hits,
            us.mean(axis=2),
        ],
        axis=-1,
    )
    histories = summary[:, :3].mean(axis=1)
    primary = histories.mean(axis=0)
    point = _contrasts(primary)
    draws = np.random.default_rng(SEED).integers(64, size=(4096, 64))
    sampled = np.stack([histories[row].mean(axis=0) for row in draws])
    ci = np.quantile(_contrasts(sampled), [0.025, 0.975], axis=0).T
    bundled = (
        identical
        and np.all(point[:3] >= 0.05)
        and np.all(ci[1:3, 0] > 0)
        and p95[2, 0] <= 1.05 * p95[1, 0]
    )
    targeted = (
        np.all(point[3:] >= 0.05)
        and np.all(ci[4:, 0] > 0)
        and p95[4, 0] <= 1.05 * p95[2, 0]
        and np.all(primary[2, 4:8] - primary[4, 4:8] <= 1)
    )
    return {
        "primary": primary,
        "twoExceptions": summary[:, 3].mean(axis=0),
        "p50": p50,
        "p95": p95,
        "point": point,
        "ci": ci,
        "passed": np.asarray([bundled, targeted]),
    }


def report():
    return {
        "run": 9190,
        "registration": d.REG,
        "sources": [d.PINS[n] for n in (9155, 9159, 9178, 9182, 9189)],
        "policies": d.ARMS,
        "seed": SEED,
        "layout": (
            "Mean SQL calls, sites, weighted errors, cost including 0.5 per extra "
            "site, R9159 query and direct16 hits, R9182 center and direct16 hits "
            "out of 512, wall and CPU microseconds. Primary percentiles use wall "
            "then CPU. Fractional SQL and time savings compare mandatory bundling "
            "with sequential reads and targeted skipping with mandatory bundling. "
            "Final two contrasts are targeted cost reductions vs stop and mandatory "
            "bundling. Gates test bundling and targeted skipping separately."
        ),
    }, grade(
        d.read(9189),
        d.source.read(9159),
        d.source.labels(),
        d.fresh.read(9182),
        d.fresh.labels(),
    )


if __name__ == "__main__":
    d.io.save(d.file(9190, "score"), *report())
