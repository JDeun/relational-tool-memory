"""Evaluate physical option pairs and exclude all readings of one tool at once."""

import numpy as np


def _bits(x):
    if not isinstance(x, np.ndarray) or x.dtype != np.bool_ or x.shape != (8, 8):
        raise ValueError("Expected 64 Boolean readings in eight physical batches")


def _effect(bits):
    # Subtraction in a signed dtype distinguishes 1 -> 0 from 0 -> 1.
    return bits[:, 1::2].astype(np.int8) - bits[:, ::2]


def _rows(hit, reference, mask):
    return {
        "rows": int(mask.sum()),
        "hits": int((hit & mask).sum()),
        "candidateGains": int((reference & ~hit & mask).sum()),
        "candidateLosses": int((~reference & hit & mask).sum()),
    }


def _arm(bits, truth, reference, previous, actual, pair_groups, row_groups):
    hit = bits == truth
    predicted = _effect(bits)
    effects = {
        "both": hit[:, ::2] & hit[:, 1::2],
        "signedHits": predicted == actual,
        "magnitudeHits": np.abs(predicted) == np.abs(actual),
        "stabilityHits": (predicted == previous) == (actual == previous),
    }

    def pairs(mask):
        return {
            **_rows(hit, reference, mask.repeat(2, axis=1)),
            "pairs": int(mask.sum()),
            **{key: int((values & mask).sum()) for key, values in effects.items()},
        }

    groups = {k: pairs(v) for k, v in pair_groups.items()}
    # Label changes can split a pair, so there is no pair metric in these strata.
    groups.update({k: _rows(hit, reference, v) for k, v in row_groups.items()})
    total = pairs(np.ones_like(actual, dtype=bool))
    per_tool = [groups[f"tool{i}"]["hits"] for i in range(8)]
    return {
        **total,
        "scenarioHits": per_tool,
        "omissionHits": [total["hits"] - n for n in per_tool],
        "groups": groups,
    }


def score(layout, prior, truth, arms, candidate, controls):
    """Report candidate gains and losses relative to each named arm.

    The outcome screens use all designated controls on both the complete and
    omitted-tool slices. Pair metrics use the second minus first physical bit.
    """
    if (
        not isinstance(layout, np.ndarray)
        or layout.dtype != np.int64
        or layout.shape != (8, 4)
        or not np.array_equal(np.sort(layout.ravel()), np.arange(32))
    ):
        raise ValueError("Expected a permutation of all 32 physical pair IDs")
    _bits(prior)
    _bits(truth)
    if (
        not isinstance(arms, dict)
        or not all(isinstance(k, str) and k for k in arms)
        or not isinstance(candidate, str)
        or candidate not in arms
        or not isinstance(controls, tuple)
        or not controls
        or not all(isinstance(k, str) and k in arms for k in controls)
        or candidate in controls
        or len(set(controls)) != len(controls)
    ):
        raise ValueError("Require a candidate and distinct named controls")
    for bits in arms.values():
        _bits(bits)
    previous, actual = _effect(prior), _effect(truth)
    pair_groups = {
        **{f"tool{i}": layout // 4 == i for i in range(8)},
        "success": layout % 4 < 2,
        "property": layout % 4 >= 2,
        "en": layout % 2 == 0,
        "ko": layout % 2 == 1,
        "effectStay": previous == actual,
        "effectChange": previous != actual,
    }
    row_groups = {
        "priorSuccess": prior,
        "priorFail": ~prior,
        "stay": prior == truth,
        "change": prior != truth,
    }
    reference = arms[candidate] == truth
    results = {
        k: _arm(bits, truth, reference, previous, actual, pair_groups, row_groups)
        for k, bits in arms.items()
    }
    ours = results[candidate]
    gap = ours["hits"] - max(results[k]["hits"] for k in controls)
    omitted = [
        count - max(results[k]["omissionHits"][i] for k in controls)
        for i, count in enumerate(ours["omissionHits"])
    ]
    return {
        "candidate": candidate,
        "controls": list(controls),
        "arms": results,
        "fullGap": gap,
        "omissionGaps": omitted,
        "passes": gap > 0 and min(omitted) > 0,
    }
