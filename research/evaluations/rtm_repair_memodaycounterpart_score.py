"""R9305. Test whether a selected-report key can reproduce both decisions."""

import numpy as np
import rtm_repair_memodaycounterpart_data as m


def summarize(data, keep, draws):
    scores = data["scores"][:, keep]
    conflict = data["conflict"][keep]
    correct = (scores > 0) == data["truth"][keep, None]
    changed = correct[..., 0] != correct[..., 1]
    flips = changed.sum(1)
    diff = np.abs(scores[..., 1] - scores[..., 0])
    n = int(keep.sum())
    maximum = diff.max(1, initial=0)
    median = np.median(diff, axis=1) if n else np.zeros(6)
    # Copy the first decision onto the second occurrence, then vice versa.
    # A loss occurs when the old answer is wrong and the new one is right.
    loss = (~correct & correct[..., ::-1]).sum(1)
    gain = (correct & ~correct[..., ::-1]).sum(1)
    hits = np.stack([correct[:, conflict].sum(1), correct[:, ~conflict].sum(1)], axis=1)
    # With only two occurrences, either constant bit disagrees exactly once
    # on a split. For matching occurrences their common bit suffices.
    positive = (scores > 0).sum(-1)
    minimum = np.minimum(positive, 2 - positive).sum(1)
    np.testing.assert_array_equal(minimum, flips)
    np.testing.assert_array_equal(
        loss + gain, np.broadcast_to(flips[:, None], loss.shape)
    )

    # Whole contexts contribute a variable number of same-institution pairs.
    delta = np.zeros((64, 4), np.int64)
    delta[keep] = changed[0].astype(int) - changed[2].astype(int)
    count = keep.reshape(16, 16).sum(1)[draws].sum(1)
    totals = delta.reshape(16, 16).sum(1)[draws].sum(1)
    valid = count > 0
    rates = totals[valid] / count[valid]
    return {
        "n": np.asarray(n),
        "flips": flips,
        "minimum": minimum,
        "maxDiff": maximum,
        "medianDiff": median,
        "hits": hits,
        "loss": loss,
        "gain": gain,
        "candidate": (n > 0) & (flips == 0) & (maximum <= 1e-4),
        "rateDiff": np.asarray(delta.sum() / n if n else 0.0),
        "validDraws": np.asarray(len(rates)),
        "ci": np.quantile(rates, [0.025, 0.975]) if len(rates) else np.zeros(2),
    }


def grade(data):
    same = data["tenant"][..., 0] == data["tenant"][..., 1]
    draws = np.random.default_rng(930401).integers(16, size=(4096, 16))
    full = summarize(data, np.ones_like(same), draws)
    subset = summarize(data, same, draws)
    return {key: np.stack((full[key], subset[key])) for key in full}


def report():
    return {
        "run": 9305,
        "registration": m.REG,
        "sources": [m.PINS[9304]],
        "seed": 930401,
        "arms": m.ARMS,
        "populations": ("all", "sameInstitution"),
        "hitOrder": ("queriedFactChanges", "otherFactChanges"),
        "reuseOrder": ("firstToSecond", "secondToFirst"),
        "layout": "Rows are populations. Minimum counts unavoidable decision mismatches across 2n requests. Rate difference is shared minus direct flip fractions with paired context intervals. Empty draws are excluded. Zero-count summaries are placeholders and ineligible.",
    }, grade(m.read(9304))


if __name__ == "__main__":
    m.io.save(m.file(9305, "score"), *report())
