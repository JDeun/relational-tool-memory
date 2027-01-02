"""Post-seal reconstruction of three retry policies on fresh SQLite worlds."""

import numpy as np
import rtm_repair_memodaycopyplan_data as plan
from rtm_repair_memodaycopyplan_replay import replay

eq = np.testing.assert_array_equal


def _sources(bank, seal):
    replay(bank, plan.read(9668), 975901)
    rng = np.random.default_rng(975904)
    sites = rng.permutation(32).reshape(4, 8)
    languages = np.empty_like(sites)
    for j in range(8):
        languages[:, j] = rng.permutation([0, 0, 1, 1])
    eq(seal["order"], sites)
    eq(seal["language"], languages)
    p = bank["prob"][..., 0, :][..., sites]
    past = bank["old"][:, None, None, None, sites] < 0
    selected = past ^ (p > 0.5)
    eq(seal["side"], selected.astype(np.uint8), strict=True)
    eq(selected[:, :, :, :2], selected[:, :, :, 2:])
    return sites, languages, p, past, selected


def _decisions(raw, seal, language, p, past, selected):
    layout = raw["layout"]
    scores = raw["scores"]
    if (
        layout.shape != (4, 8)
        or layout.dtype.kind not in "iu"
        or scores.shape != (2, 4, 4, 8)
        or scores.dtype != np.float32
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Invalid fixed endpoint capture")
    eq(np.sort(layout.ravel()), np.arange(32))
    # Restore the original context, language and A/B order. No adaptive
    # predictions or positions from the pilot participate in the replay.
    canonical = scores.reshape(2, 4, 32)[:, :, np.argsort(layout.ravel())]
    address = 4 * np.arange(8) + 2 * language
    code = address + selected
    old = address + past
    decisions = np.empty((3, 4, *p.shape[:-1]), np.uint8)
    pred = np.empty((7, 4, *p.shape), bool)
    strength = np.abs(1 - 2 * p)
    for arm in range(4):
        one, two = canonical[:, arm]
        margin = np.abs(one[code])
        first = one[code] > 0
        second = two[code] > 0
        # Scan in context order with strict comparisons for first-index ties.
        # The logistic factor equals 1/(1+exp(|margin|)) without overflow.
        weighted = strength * np.exp(-np.logaddexp(0, margin))
        for policy, priority in enumerate((-margin, weighted)):
            best = priority[..., 0].copy()
            pick = np.zeros_like(best, dtype=np.uint8)
            for j in range(1, 8):
                better = priority[..., j] > best
                pick[better] = j
                best[better] = priority[..., j][better]
            decisions[policy, arm] = pick
        decisions[2, arm] = decisions[0, 0]
        pred[0, arm] = first
        pred[1, arm] = second
        for policy in range(3):
            retry = decisions[policy, arm, ..., None] == np.arange(8)
            pred[2 + policy, arm] = np.where(retry, second, first)
        pred[5, arm] = one[old] > 0
        pred[6, arm] = one[code ^ 1] > 0
    eq(seal["pick"], decisions, strict=True)
    eq(seal["pred"], pred, strict=True)
    eq(decisions[..., :2, :], decisions[..., 2:, :])
    eq(pred[..., :2, :, :], pred[..., 2:, :, :])
    return pred


def _contrasts(pred, answers):
    # Aggregate twins within history and keep all arms, phases and copy
    # conditions paired. Do not resample the eight reused text contexts.
    hits = (pred == answers[None, None, :, None, :, None]).sum((-2, -1))
    mean = hits.mean((2, 4))
    stale = hits[..., 1].mean(-1)
    diff = np.concatenate((stale[3] - stale[2], stale[3, 3] - stale[3, 1:3]))
    n = hits.shape[2]
    rng = np.random.default_rng(975905)
    multiplicity = np.stack(
        [np.bincount(rng.integers(n, size=n), minlength=n) for _ in range(4096)]
    )
    draws = multiplicity.astype(float) @ diff.transpose(1, 0, 2).reshape(n, -1)
    ci = np.percentile(draws.reshape(4096, 6, 3) / n, [2.5, 97.5], axis=0)
    return mean, diff.mean(1), np.moveaxis(ci, 0, -1)


def check(bank, raw, seal, score):
    """Check SQL, all selections and predictions before reconstructing truth."""
    sites, language, p, past, selected = _sources(bank, seal)
    pred = _decisions(raw, seal, language, p, past, selected)
    rng = np.random.default_rng(975801)
    positive = rng.integers(2, size=8)
    layout = np.arange(32).reshape(8, 4).T.copy()
    for context in range(8):
        rng.shuffle(layout[:, context])
    for row in layout:
        rng.shuffle(row)
    eq(raw["layout"], layout)
    actual = bank["truth"][:, :, sites] < 0
    mean, delta, ci = _contrasts(pred, actual == positive)
    eq(score["mean"], mean)
    eq(mean[..., :2], mean[..., 2:])
    eq(score["delta"], delta)
    np.testing.assert_allclose(score["ci"], ci, rtol=0, atol=1e-12, equal_nan=False)
    passed = (delta[:, 1] > 0) & (ci[:, 1, 0] > 0) & (delta[:, [0, 2]] >= 0).all(1)
    source_hits = (selected == actual[:, None, :, None]).sum((-1, -2)).mean((0, 2))
    return {
        "reproduced": True,
        "restored": True,
        "sourceHits": source_hits.tolist(),
        "passed": passed.tolist(),
        "beatsBoth": bool(passed[-2:].all()),
    }
