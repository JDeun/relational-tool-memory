"""R8842. Verify delayed sign decisions and paired recovery gates."""

import numpy as np
import rtm_repair_memodaystopflip_data as data
from rtm_repair_memodayadaptive_check import _field

_PANEL = (64, 128, 8)
_LOG = (2, 4, *_PANEL)
eq = np.testing.assert_array_equal


def _released(counts):
    """Eight completed batches, through t-4, before the present decision."""
    prefix = np.zeros((64, 129, counts.shape[2]), dtype=np.int64)
    np.cumsum(counts, axis=1, out=prefix[:, 1:])
    stop = np.maximum(0, np.arange(128) - 3)
    return prefix[:, stop] - prefix[:, np.maximum(stop - 8, 0)]


def overrides(active, signal):
    """A missing anchor uses a slot. An inactive estimator erases prior votes."""
    positive = signal == 1
    votes = positive.astype(np.int64)
    votes[:, 1:] += positive[:, :-1] & active[:, 1:]
    votes[:, 2:] += positive[:, :-2] & active[:, 1:-1] & active[:, 2:]
    return np.where(active, np.where(votes >= 2, 2, positive), 0)


def check(public, policy, truth):
    first, second, changed = (
        _field(public, name, _PANEL) for name in ("first", "second", "changed")
    )
    tie = _field(public, "tie", _PANEL, high=7)
    if not np.all(np.sort(tie, axis=-1) == np.arange(8)):
        raise ValueError("Invalid priority permutation")
    source = _field(truth, "source", _PANEL)
    probe = _field(truth, "probe", (2, *_PANEL))
    calls = _field(policy, "calls", _LOG)
    choice = _field(policy, "choice", _LOG)
    seen = _field(policy, "seen", _LOG, low=-1)
    signal = _field(policy, "signal", (2, 64, 128), low=-1)
    override = _field(policy, "override", (2, 64, 128), high=2)
    eq(seen, np.where(calls, probe[:, None], -1), err_msg="seen")
    eq(calls[:, 2], calls[:, 3], err_msg="same monitoring queries")
    group = np.where(first != second, 0, 2 - changed)
    rank = group * 8 + tie
    stable = group == 2
    anchor = stable & (tie == np.where(stable, tie, 8).min(-1, keepdims=True))
    member = group[..., None] == np.arange(3)
    bad = _released((member & (source != first)[..., None]).sum(2)) + 1
    total = _released(member.sum(2)) + 2
    denominator = np.take_along_axis(total, group, axis=-1)
    old_bad = np.minimum(2 * np.take_along_axis(bad, group, axis=-1), denominator)
    for c, arm in np.ndindex(2, 4):
        observed = seen[c, arm]
        wrong = (observed >= 0) & (observed != source)
        failures = _released(wrong.sum(-1, keepdims=True)) + 1
        trials = _released((observed >= 0).sum(-1, keepdims=True)) + 2
        adverse = 2 * failures > trials
        monitor = anchor & adverse & (arm >= 2)
        priority = np.where(monitor, -1, rank)
        query = priority <= np.partition(priority, 2, axis=-1)[..., 2:3]
        eq(calls[c, arm], query, err_msg=f"calls condition {c} arm {arm}")
        if arm == 0:
            failures, trials = (
                np.where(adverse, 1, failures),
                np.where(adverse, 2, trials),
            )
        elif arm == 3:
            votes = np.where(
                monitor.any(-1), (monitor & (observed == first)).any(-1), -1
            )
            eq(signal[c], votes, err_msg="signal")
            action = overrides(adverse[..., 0], votes)
            eq(override[c], action, err_msg="override")
            action = action[..., None]
            failures = np.where(action > 0, 1, failures)
            trials = np.where(action == 2, 5, np.where(action == 1, 2, trials))
        # For evidence probabilities a,b of source one, the sign of
        # ab - (1-a)(1-b) equals the sign of (2a-1) + (2b-1).
        # Cross-multiply these signed reliabilities without division.
        prior = (2 * first - 1) * (denominator - old_bad)
        fresh = np.where(query, (2 * observed - 1) * (trials - 2 * failures), 0)
        margin = prior * trials + fresh * denominator
        selected = np.where(margin == 0, first, margin > 0)
        eq(choice[c, arm], selected, err_msg=f"choice condition {c} arm {arm}")
    return choice == source


def _contrast(hits, size):
    """Weight each stream by its multiplicity in each paired bootstrap draw."""
    n = hits.shape[-1]
    draws = np.random.default_rng(883901).integers(n, size=(4096, n))
    weights = np.stack([np.bincount(row, minlength=n) for row in draws])
    diff = hits[:, 3:4] - hits[:, :3]
    estimate = diff.sum(-1) / (n * size)
    ordered = np.sort(diff @ weights.T, axis=-1)
    limits = []
    for numerator in (1, 39):
        i, r = divmod(4095 * numerator, 40)
        limits.append(
            ((40 - r) * ordered[..., i] + r * ordered[..., i + 1]) / (40 * n * size)
        )
    return estimate, np.stack(limits, axis=-1)


def summarize(correct, regime):
    eq(correct.shape, _LOG)
    eq(regime.shape, _PANEL[:2])
    blocks = regime[:, ::32]
    eq(regime, blocks.repeat(32, axis=1))
    eq(np.sort(blocks, axis=-1), np.tile(np.arange(4), (64, 1)))
    hits = correct.sum((-2, -1), dtype=np.int64)
    by_regime = np.stack(
        [correct[:, :, regime == k].sum((-2, -1)) for k in range(4)], axis=-1
    )
    early, late = [], []
    for i, seq in enumerate(blocks):
        high = int(seq.argmax())
        if high < 3 and seq[high + 1] < 2:
            start = 32 * (high + 1)
            after = correct[:, :, i, start : start + 32]
            early.append(after[:, :, :8].sum((-2, -1)))
            late.append(after[:, :, -8:].sum((-2, -1)))
    if not early:
        raise ValueError("No qualifying recovery streams")
    recovery = np.stack(early, axis=-1)
    n = len(early) * 64
    overall, overall_ci = _contrast(hits, 1024)
    first, first_ci = _contrast(recovery, 64)
    delta = np.stack([overall, first], axis=1)
    ci = np.stack([overall_ci, first_ci], axis=1)
    all_difference = hits.sum(-1)
    early_hits = recovery.sum(-1)
    passed = (
        100 * (all_difference[0, 3] - all_difference[0, 0]) >= 65536
        and overall_ci[0, 0, 0] > 0
        and 100 * (early_hits[0, 0] - early_hits[0, 3]) <= 2 * n
        and 100 * (early_hits[0, 3] - early_hits[0, 1]) >= 5 * n
        and first_ci[0, 2, 0] > 0
        and 200 * (all_difference[1, 0] - all_difference[1, 3]) <= 65536
    )
    return {
        "hits": hits,
        "byRegime": by_regime,
        "n": np.asarray(n),
        "early": early_hits,
        "late": np.sum(late, axis=0),
        "delta": delta,
        "ci": ci,
        "passed": np.asarray(passed),
    }


def report():
    public, policy, truth, score = map(data.read, range(8838, 8842))
    checked = summarize(check(public, policy, truth), truth["regime"])
    for field, expected in checked.items():
        if field in ("ci", "delta"):
            np.testing.assert_allclose(
                score[field], expected, atol=1e-14, rtol=1e-13, err_msg=field
            )
        else:
            eq(score[field], expected, err_msg=field)
    return {
        "run": 8842,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in range(8838, 8842)],
        "layout": "Delayed feedback, monitor agreement and resets, exact source comparisons and paired recovery gates.",
    }, {"reproduced": np.ones((2, 4), dtype=bool), "passed": checked["passed"]}


if __name__ == "__main__":
    data.io.save(data.file(8842, "verify"), *report())
