"""R9186. Score the expectation cap in two frozen bilingual panels."""

import numpy as np
import rtm_repair_memodaylosscap_measure as d
from rtm_repair_memodaydemandcost_score import _contrasts, _outcomes


def grade(raw, old, old_labels, new, new_labels):
    counts = raw["counts"]
    if (
        np.any(counts[..., :2] != [8, 9])
        or not np.isin(counts, (8, 9)).all()
        or (counts[..., 3] < counts[..., 2]).any()
    ):
        raise ValueError("Inconsistent selective readings")
    times = np.stack([raw["wall"], raw["cpu"]], axis=-1)
    if np.any(times <= 0):
        raise ValueError("Expected positive clocks")
    other = {"pred": new["pred"][:, [0, 1, 2, 3, 5]], "direction": new["direction"]}
    errors, before = _outcomes(raw, old, old_labels)
    second, after = _outcomes(raw, other, new_labels)
    np.testing.assert_array_equal(errors, second)
    sites = counts.mean(axis=2)
    cost = errors + 0.5 * (sites - 8)
    us = times.astype(float) / 1000
    p50, p95 = np.quantile(us[:, :3], [0.5, 0.95], axis=(0, 1, 2))
    summary = np.concatenate(
        [
            np.stack([sites - 5, sites, errors, cost], axis=-1),
            before,
            after,
            us.mean(axis=2),
        ],
        axis=-1,
    )
    history = summary[:, :3].mean(axis=1)
    primary = history.mean(axis=0)
    keep = [0, 1, 2, 3, 4, 5, 8, 9]
    point = _contrasts(primary[:, keep])
    samples = np.random.default_rng(918605).integers(64, size=(4096, 64))
    sample = history[samples].mean(axis=1)
    ci = np.quantile(_contrasts(sample[..., keep]), [0.025, 0.975], axis=0).T
    loss = primary[1, 4:8] - primary[3, 4:8]
    passed = (
        np.all(point >= 0.05)
        and np.all(ci[[0, 1, 3, 4], 0] > 0)
        and p95[3, 0] <= 1.05 * p95[1, 0]
        and np.all(loss <= 1)
    )
    return {
        "primary": primary,
        "twoExceptions": summary[:, 3].mean(0),
        "p50": p50,
        "p95": p95,
        "point": point,
        "ci": ci,
        "passed": np.asarray(passed),
    }


def report():
    return {
        "run": 9186,
        "registration": d.REG,
        "sources": [d.PINS[k] for k in (9155, 9159, 9178, 9182, 9185)],
        "policies": d.ARMS,
        "seed": 918605,
        "layout": "Mean SQL calls, sites, weighted errors, errors plus half an error per extra inspection, R9159 query and direct16, R9182 center and direct16 weighted hits per 512 actions, wall and CPU microseconds. Paired primary differences in cost versus stop and mandatory, then relative SQL, wall and CPU savings versus mandatory. No new backbone inference in this stage.",
    }, grade(
        d.read(9185),
        d.source.read(9159),
        d.source.labels(),
        d.fresh.read(9182),
        d.fresh.labels(),
    )


if __name__ == "__main__":
    d.io.save(d.file(9186, "score"), *report())
