"""R8743–8749. Separate source following from recovering the true delivery day."""

from fractions import Fraction

import numpy as np


def _inputs(pred, choice, first, future, source, target, arithmetic):
    arrays = tuple(
        map(np.asarray, (pred, choice, first, future, source, target, arithmetic))
    )
    shapes = ((64, 7, 5), (64,), (64,), (64, 4, 2), (64,), (64, 4), (64,))
    for x, shape, limit in zip(arrays, shapes, (8, 2, 2, 8, 2, 8, 8), strict=True):
        if x.dtype != np.int64 or x.shape != shape or ((x < 0) | (x >= limit)).any():
            raise ValueError("Expected complete int64 source bits and day codes")
    future, source, target = arrays[3:6]
    if not np.all(np.sort(future.reshape(64, 8), axis=1) == np.arange(8)):
        raise ValueError("Each policy must offer each day exactly once")
    if not np.array_equal(target, future[np.arange(64), :, source]):
        raise ValueError("The true source and target days disagree")
    return arrays


def grade(pred, choice, first, future, source, target, arithmetic):
    """Compare off, copied and explicit sources against both possible instructions.

    An off answer participates twice in pooled tests, once per instructed source.
    The gate covers behavioral outcomes only. Cache and logit checks are separate.
    """
    pred, choice, first, future, source, target, arithmetic = _inputs(
        pred, choice, first, future, source, target, arithmetic
    )
    idx = np.arange(64)
    views = np.stack((pred[:, [0, 0]], pred[:, 1:3], pred[:, 3:5]), axis=1)
    matched = views[..., :4] == future.swapaxes(1, 2)[:, None]
    instructed = matched.sum(axis=(0, 3))
    joint = matched.all(axis=2).sum(axis=(0, 2))
    complete = matched.all(axis=(2, 3)).sum(axis=0)
    pooled = instructed.sum(axis=1) / 512
    delta = pooled[1] - pooled[[2, 0]]

    copy = pred[idx, 1 + choice]
    explicit = pred[idx, 3 + choice]
    selected = future[idx, :, choice]
    opposite = future[idx, :, 1 - choice]
    actual = (
        np.stack(
            (
                pred[:, 0, :4],
                pred[idx, 1 + first, :4],
                copy[:, :4],
                explicit[:, :4],
                pred[:, 5, :4],
                pred[:, 6, :4],
                future[idx, :, first],
                selected,
            ),
            axis=1,
        )
        == target[:, None]
    )
    truth = actual.sum(axis=(0, 2))
    stale, repaired = actual[:, 4], actual[:, 5]
    extra = (pred[:, 5:7, :4] == np.stack((opposite, selected), axis=1)).sum(
        axis=(0, 2)
    )
    restored = np.count_nonzero(pred[:, 6, :4] == copy[:, :4])
    damaged = np.count_nonzero(pred[:, 5, :4] == pred[idx, 2 - choice, :4])
    math_answers = np.column_stack((pred[:, 0, 4], copy[:, 4], explicit[:, 4]))
    math_hits = (math_answers == arithmetic[:, None]).sum(axis=0)
    math_both = (views[..., 4] == arithmetic[:, None, None]).sum(axis=(0, 2))
    gate = (
        (instructed[1] * 10 >= 9 * 256).all()
        and joint[1] * 5 >= 4 * 256
        and complete[1] * 5 >= 3 * 64
        and delta[0] >= -0.02
        and delta[1] >= 0.20
        and restored == 256
        and (math_hits[1] - math_hits[0]) * 100 >= -2 * 64
        and (math_both[1] - math_both[0]) * 100 >= -2 * 128
    )
    return {
        "instructed": instructed,
        "joint": joint,
        "complete": complete,
        "pooled": pooled,
        "delta": delta,
        "truth": truth,
        "arithmetic": math_hits,
        "arithBoth": math_both,
        "extra": extra,
        "restored": np.asarray(restored, dtype=np.int64),
        "opposite": np.asarray(damaged, dtype=np.int64),
        "stale": np.asarray((~stale).sum()),
        "fixed": np.asarray((~stale & repaired).sum()),
        "lost": np.asarray((stale & ~repaired).sum()),
        "gate": np.asarray(gate, dtype=bool),
    }


def recount(pred, choice, first, future, source, target, arithmetic):
    """Revisit each policy and order explicitly, checking gates as exact fractions."""
    pred, choice, first, future, source, target, arithmetic = _inputs(
        pred, choice, first, future, source, target, arithmetic
    )
    instructed = np.zeros((3, 2), dtype=np.int64)
    joint = np.zeros(3, dtype=np.int64)
    complete = np.zeros(3, dtype=np.int64)
    truth = np.zeros(8, dtype=np.int64)
    math_hits = np.zeros(3, dtype=np.int64)
    math_both = np.zeros(3, dtype=np.int64)
    extra = np.zeros(2, dtype=np.int64)
    restored = opposite = stale = fixed = lost = 0
    for i, replies in enumerate(pred.tolist()):
        use, prior = int(choice[i]), int(first[i])
        for k, (left, right) in enumerate(((0, 0), (1, 2), (3, 4))):
            pair = (replies[left], replies[right])
            math_hits[k] += pair[use][4] == arithmetic[i]
            math_both[k] += sum(row[4] == arithmetic[i] for row in pair)
            both = 0
            for j, (a, b) in enumerate(future[i].tolist()):
                ok_a, ok_b = pair[0][j] == a, pair[1][j] == b
                instructed[k, 0] += ok_a
                instructed[k, 1] += ok_b
                both += ok_a and ok_b
            joint[k] += both
            complete[k] += both == 4
        for j, correct in enumerate(target[i].tolist()):
            days = [row[j] for row in replies]
            answer = [days[k] for k in (0, 1 + prior, 1 + use, 3 + use, 5, 6)]
            answer.extend((future[i, j, prior], future[i, j, use]))
            for k, day in enumerate(answer):
                truth[k] += day == correct
            extra[0] += days[5] == future[i, j, use ^ 1]
            extra[1] += days[6] == future[i, j, use]
            restored += days[6] == days[1 + use]
            opposite += days[5] == days[1 + (use ^ 1)]
            stale += days[5] != correct
            fixed += days[5] != correct and days[6] == correct
            lost += days[5] == correct and days[6] != correct

    off, copy, explicit = [Fraction(int(a + b), 512) for a, b in instructed]
    gate = (
        min(Fraction(int(n), 256) for n in instructed[1]) >= Fraction(9, 10)
        and Fraction(int(joint[1]), 256) >= Fraction(4, 5)
        and Fraction(int(complete[1]), 64) >= Fraction(3, 5)
        and explicit - copy <= Fraction(1, 50)
        and copy - off >= Fraction(1, 5)
        and restored == 256
        and Fraction(int(math_hits[0] - math_hits[1]), 64) <= Fraction(1, 50)
        and Fraction(int(math_both[0] - math_both[1]), 128) <= Fraction(1, 50)
    )
    return {
        "instructed": instructed,
        "joint": joint,
        "complete": complete,
        "pooled": np.array([off, copy, explicit], dtype=np.float64),
        "delta": np.array([copy - explicit, copy - off], dtype=np.float64),
        "truth": truth,
        "arithmetic": math_hits,
        "arithBoth": math_both,
        "extra": extra,
        "restored": np.asarray(restored, dtype=np.int64),
        "opposite": np.asarray(opposite, dtype=np.int64),
        "stale": np.asarray(stale, dtype=np.int64),
        "fixed": np.asarray(fixed, dtype=np.int64),
        "lost": np.asarray(lost, dtype=np.int64),
        "gate": np.asarray(gate, dtype=bool),
    }
