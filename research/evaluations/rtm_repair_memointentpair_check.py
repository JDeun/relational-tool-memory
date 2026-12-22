"""R8148. Reconstruct receipt-based targets and check the intent intervention."""

import numpy as np
from rtm_repair_memopairwrite_check import _targets


def _contrasts(counts):
    competitors = counts[..., [2, 3, 4, 9]].copy()
    competitors[..., 3] = counts[..., 9:].max(-1)
    return (counts[..., 0, None] - competitors) / 32


def _bands(hard):
    # Resample the actual Boolean pair outcomes, independently within
    # language. Repeat the direct winner selection inside each draw.
    indices = np.random.default_rng(814302).integers(16, size=(4096, 2, 16))
    indices[:, 1] += 16
    bands = np.empty((2, 4, 2), float)
    for m in range(2):
        trials = hard[m, indices].sum(axis=(1, 2))
        bands[m] = np.percentile(_contrasts(trials), [2.5, 97.5], axis=0).T
    return bands


def _diagnose(actions, goal, selected, match):
    # Rows are flattened within a register, preserving groups of sixteen.
    correct_record = selected == match
    # Each request has a distinct matching record. The nonmatching record
    # therefore predicts exactly the companion request's target quantity.
    direct = np.where(correct_record, goal, goal[:, np.arange(512) ^ 1])
    np.testing.assert_array_equal(actions[..., 23], direct, err_msg="direct U")
    teacher = np.where(correct_record, actions[..., 0], actions[..., 1])
    teacher_hits = teacher == goal
    teacher_wins = teacher_hits.reshape(2, 2, 32, 16).all(-1)
    neural_error = actions[..., 0] != goal
    direct_error = actions[..., 23] != goal
    kinds = (
        neural_error & direct_error,
        neural_error & ~direct_error,
        ~neural_error & direct_error,
    )
    errors = np.stack([event.sum(-1) for event in kinds], axis=-1)
    denom = np.zeros((2, 2, 2), np.int64)
    hits = np.zeros_like(denom)
    switched = actions[..., 0] != actions[..., 7]
    for card in range(2):
        mask = selected == card
        denom[..., card] = mask.sum(-1)
        hits[..., card] = (mask & (switched == (card == 0))).sum(-1)
    if not denom.all():
        raise ValueError("Expected selections of both displayed records")
    return {
        "teacherCounts": teacher_wins.sum(2),
        "agreement": (actions[..., 0] == actions[..., 23]).mean(2),
        "errors": errors,
        "corrupt": hits / denom,
        "gateRates": hits.sum(1) / denom.sum(1),
    }, {
        "teacherWins": teacher_wins,
        "teacherAccuracy": teacher_hits.mean(-1),
        "selectionCounts": correct_record.reshape(2, 2, 32, 16).all(-1).sum(-1),
        "selectionAccuracy": correct_record.mean(-1),
    }


def check(amount, keys, match, selected, restored, general, score):
    """Check the score without drawing on any labels from the scoring program."""
    if (
        amount.shape != (2, 2, 32, 4, 2, 2, 26)
        or amount.dtype.kind not in "iu"
        or not np.isin(amount, (6, 7)).all()
    ):
        raise ValueError("Expected 26 integer decisions for each request")
    if (
        selected.shape != (2, 1024)
        or selected.dtype.kind not in "biu"
        or not np.isin(selected, (0, 1)).all()
    ):
        raise ValueError("Expected a displayed card for each request")
    if any(x.shape != (2,) or x.dtype.kind != "b" for x in (restored, general)):
        raise ValueError("Expected per-model preservation checks")
    target, changed = _targets(keys, match)
    actions = amount.reshape(2, 2, 512, 26)
    goal = target.reshape(2, 512)
    expected, extra = _diagnose(
        actions, goal, selected.reshape(2, 2, 512), match[512:].reshape(2, 512)
    )
    correct = actions == goal[None, ..., None]
    wins = correct.reshape(2, 2, 32, 16, 26).all(3)
    counts = wins.sum(2)
    hard = counts[:, 1]
    plain_gap = counts[:, 0, 0] - counts[:, 0, 2]
    delta = _contrasts(hard)
    interval = _bands(wins[:, 1])
    improved = (
        (hard[:, 0] >= 24)
        & (delta[:, 0] >= 4 / 32)
        & (interval[:, 0, 0] > 0)
        & (plain_gap >= -2)
        & restored
        & general
        & (expected["gateRates"] >= 0.95).all(1)
    )
    internal = (
        improved
        & (delta[:, 1:] >= 2 / 32).all(1)
        & (interval[:, 1:, 0] > 0).all(1)
        & (hard[:, 0] > hard[:, 5:7].max(1))
    )
    expected.update(
        counts=counts,
        plainGap=plain_gap,
        delta=delta,
        interval=interval,
        improved=improved,
        internal=internal,
    )
    extra.update(
        wins=wins,
        accuracy=correct.mean(2),
        language=wins.reshape(2, 2, 2, 16, 26).sum(3),
        languageAccuracy=correct.reshape(2, 2, 2, 256, 26).mean(3),
    )
    for name, condition in (
        ("change", changed),
        ("equal", target != target[..., ::-1]),
    ):
        subset = condition.reshape(2, 512)
        split = np.empty((2, 2, 2, 26))
        for register in (0, 1):
            for value in (0, 1):
                split[:, register, value] = correct[:, register][
                    :, subset[register] == value
                ].mean(1)
        extra[name] = split
    expected.update(extra)
    for name, value in expected.items():
        if value.dtype.kind == "f":
            np.testing.assert_allclose(
                score[name], value, rtol=0, atol=1e-12, strict=True, err_msg=name
            )
        else:
            np.testing.assert_array_equal(score[name], value, strict=True, err_msg=name)
    return {
        name: expected[name]
        for name in ("counts", "delta", "interval", "teacherCounts", "gateRates")
    }
