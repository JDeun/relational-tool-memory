"""Paired decision checks for eight tools, six contexts and two languages."""

import numpy as np


def _require_bool(x, shape):
    if not isinstance(x, np.ndarray) or x.dtype != np.bool_ or x.shape != shape:
        raise ValueError(f"Expected Boolean array of shape {shape}")


def _effect(bits):
    return bits[..., 1].astype(np.int8) - bits[..., 0]


def _compare(metrics, controls):
    ours = metrics["positive"]
    best = max(metrics[k]["hits"] for k in controls)
    gap = ours["hits"] - best
    omitted = [
        count - max(metrics[k]["omissions"][tool] for k in controls)
        for tool, count in enumerate(ours["omissions"])
    ]
    return {
        "fullGap": gap,
        "omissionGaps": omitted,
        "passes": gap > 0 and min(omitted) > 0,
        "strongest": [k for k in controls if metrics[k]["hits"] == best],
    }


def score(arms, truth, controls):
    """Score 192 readings and 96 translated pairs against 96 tool observations.

    Gains and losses measure positive relative to the named arm. Each omitted
    tool removes 24 readings and permits a different strongest competitor.
    """
    _require_bool(truth, (8, 6, 2))
    if (
        not isinstance(arms, dict)
        or not all(isinstance(k, str) and k for k in arms)
        or "positive" not in arms
        or not isinstance(controls, tuple)
        or len(controls) < 2
        or not all(isinstance(k, str) and k in arms for k in controls)
        or len(set(controls)) != len(controls)
        or "positive" in controls
        or "folded" not in controls
    ):
        raise ValueError("Expected positive, folded and distinct comparison arms")
    for bits in arms.values():
        _require_bool(bits, (8, 6, 2, 2))

    target = truth[:, :, None, :]
    positive = arms["positive"] == target
    actual = _effect(target)
    effect = (actual != 0)[..., None]
    metrics = {}
    for name, bits in arms.items():
        hit = bits == target
        by_tool = hit.sum(axis=(1, 2, 3))
        hits = int(by_tool.sum())
        metrics[name] = {
            "hits": hits,
            "both": int(hit.all(axis=-1).sum()),
            "signed": int((_effect(bits) == actual).sum()),
            "byTool": by_tool.tolist(),
            "byLanguage": hit.sum(axis=(0, 1, 3)).tolist(),
            "bySetting": hit.sum(axis=(0, 1, 2)).tolist(),
            "omissions": (hits - by_tool).tolist(),
            "gains": int((positive & ~hit).sum()),
            "losses": int((~positive & hit).sum()),
            "effectHits": int((hit & effect).sum()),
            "stableHits": int((hit & ~effect).sum()),
        }
    return {
        "arms": metrics,
        **_compare(metrics, controls),
        "withoutFolded": _compare(metrics, tuple(k for k in controls if k != "folded")),
    }
