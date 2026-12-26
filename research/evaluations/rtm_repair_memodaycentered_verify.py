"""R8872. Reconstruct cross-domain thresholds and within-question rankings."""

from statistics import median

import numpy as np
import rtm_repair_memodaycentered_data as data
import rtm_repair_memodaynotice_data as notice
from rtm_repair_memodayonestate_verify import _check
from rtm_repair_memodayserve_verify import _percentile

eq = np.testing.assert_array_equal
SHAPE = (2, 64, 8, 2, 4)


def thresholds(raw, adjusted):
    """Use only the opposite domain's 16 same-language policies per threshold."""
    z = raw["margins"]
    _check(z, SHAPE, "margins")
    first = (z > 0).astype(np.int64)
    eq(raw["pred"], first, strict=True, err_msg="original decisions")
    centers = np.empty((2, 2, 2, 8))
    second = np.empty_like(first)
    for model, held, language, method in np.ndindex(centers.shape):
        ref = range(32 * (1 - held) + language, 32 * (2 - held), 2)
        seen = z[model, ref, method].ravel().tolist()
        center = median(seen)
        centers[model, held, language, method] = center
        dest = slice(32 * held + language, 32 * (held + 1), 2)
        second[model, dest, method] = z[model, dest, method] > center
    eq(adjusted["median"], centers, strict=True, err_msg="cross-domain median")
    eq(adjusted["pred"], second, strict=True, err_msg="centered decisions")
    return np.stack((first, second), axis=1)


def ordering(margins, reports):
    """Count the four positive/negative comparisons within each policy and source."""
    total = np.zeros((8, 2), dtype=np.int64)
    for i, source in np.ndindex(64, 2):
        positive = np.flatnonzero(reports[i, :, source])
        negative = np.flatnonzero(reports[i, :, source] == 0)
        if len(positive) != 2 or len(negative) != 2:
            raise ValueError("Expected two reports per polarity and source")
        for yes in positive:
            for no in negative:
                pos = margins[i, :, source, yes]
                neg = margins[i, :, source, no]
                total[:, source] += 2 * (pos > neg) + (pos == neg)
    return total / (2 * 64 * 4)


def _paired(correct):
    """Keep answers fixed and apply common family resampling multiplicities."""
    families = correct.reshape(2, 32, 2, 8, 4).sum((2, 4))
    controls = np.stack([families[0, :, 2], *(families[1, :, k] for k in (0, 1, 3))])
    net = families[1, :, 2] - controls
    draws = np.random.default_rng(887001).integers(32, size=(4096, 32))
    counts = np.stack([np.bincount(indices, minlength=32) for indices in draws])
    rates = np.sort(net @ counts.T, axis=-1) / 256
    limits = [[_percentile(row, q) for q in (0.025, 0.975)] for row in rates]
    return net.sum(1) / 256, np.array(limits)


def audit(pred, margins, choice, truth):
    reports = truth["truth"]
    selected = np.stack(
        [pred[:, i, :, source] for i, source in enumerate(choice)], axis=1
    )
    right = selected == truth["target"][None, :, None, :]
    following = selected == reports[np.arange(64), :, choice][None, :, None, :]
    hits = right.sum((1, 3))
    ranks = ordering(margins, reports)
    delta, ci = _paired(right)
    return {
        "hits": hits,
        "fidelity": following.sum((1, 3)),
        "yes": selected.sum((1, 3)),
        "changed": (pred[:, :, :, 0] != pred[:, :, :, 1]).sum((1, 3)),
        "constant": np.isin(selected.sum(-1), (0, 4)).sum(1),
        "ordering": ranks,
        "pairRate": (ranks[:, 0] + ranks[:, 1]) / 2,
        "delta": delta,
        "ci": ci,
        "passed": hits[1, 2] >= hits[0, 2] + 8
        and 100 * hits[1, 2] >= 55 * 256
        and ci[0, 0] > 0,
        "unique": all(
            hits[1, 2] >= hits[1, k] + 6 and ci[j, 0] > 0
            for j, k in enumerate((0, 1, 3), start=1)
        ),
    }


def report():
    raw, adjusted = notice.read(8857), data.read(8870)
    versions = thresholds(raw, adjusted)
    choice, truth = notice.read(8854)["choice"], notice.labels()
    _check(choice, (64,), "choice", codes=2)
    _check(truth["truth"], (64, 4, 2), "truth", codes=2)
    _check(truth["source"], (64,), "source", codes=2)
    eq(truth["target"], truth["truth"][np.arange(64), :, truth["source"]])
    pairs = truth["truth"] @ np.array([2, 1])
    eq(np.sort(pairs, axis=1), np.tile(np.arange(4), (64, 1)))
    rows = [audit(versions[i], raw["margins"][i], choice, truth) for i in range(2)]
    checks = {k: np.stack([row[k] for row in rows]) for k in rows[0]}
    score = data.read(8871)
    for key, value in checks.items():
        eq(score[key].shape, value.shape, err_msg=key)
        if value.dtype.kind == "f":
            np.testing.assert_allclose(
                score[key], value, rtol=1e-12, atol=1e-12, err_msg=key
            )
        else:
            eq(score[key], value, err_msg=key)
    return {
        "run": 8872,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8854, 8857, 8870, 8871)],
        "layout": "Opposite-domain medians, exact report pair ordering, and fixed-decision paired family intervals.",
    }, {
        "reproduced": np.ones(2, dtype=bool),
        "passed": checks["passed"],
        "unique": checks["unique"],
    }


if __name__ == "__main__":
    data.io.save(data.file(8872, "verify"), *report())
