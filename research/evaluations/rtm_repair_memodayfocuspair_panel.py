"""Reconstruct the R9267 bilingual panels and join each recorded experience."""

import numpy as np
from rtm_repair_memodayfocuspair_ferry import ROWS as ferry
from rtm_repair_memodayfocuspair_theatre import ROWS as theatre

eq = np.testing.assert_array_equal


def _training(source):
    """Select the first occurrence of each truth value on the first report side."""
    text = source["train_reports"]
    labels = source["labels"]
    if (
        source["train_questions"].shape != (64,)
        or text.shape != (64, 4, 2)
        or labels.shape != text.shape
        or not np.isin(labels, [0, 1]).all()
    ):
        raise ValueError("Unexpected R9192 training panel")
    truth = labels[..., 0]
    eq(truth.sum(axis=1), 2)
    selected = text[
        np.arange(64)[:, None], np.stack((truth.argmax(1), truth.argmin(1)), axis=1), 0
    ]
    reports = []
    for context, language in np.ndindex(16, 2):
        slot = 4 * context + language
        row = []
        for x, y in np.ndindex(2, 2):
            a, b = selected[slot, x], selected[slot + 2, y]
            row.append(f"{b} {a}" if context % 2 else f"{a} {b}")
        reports.append(row)
    return source["train_questions"], np.asarray(reports).reshape(16, 2, 4)


def _texts(source, bank):
    if len(ferry) != 8 or len(theatre) != 8:
        raise ValueError("Expected eight ferry and eight theatre contexts")
    rows = np.asarray(ferry + theatre)
    if rows.shape != (16, 2, 6):
        raise ValueError("Unexpected paired question layout")
    questions, reports = _training(source)
    train = set(questions.flat) | set(reports.flat)
    test = set(rows.flat)
    if (
        len(train) != 192
        or len(test) != 192
        or any(not s.strip() for s in train | test)
    ):
        raise ValueError("Each panel must contain 192 distinct nonempty texts")
    if train & test or any(
        test.intersection(source[k].flat) for k in ("train_reports", "train_questions")
    ):
        raise ValueError("An evaluation text was used for training")
    eq(bank["train_questions"], questions)
    for key in ("questions", "train_questions"):
        if bank[key].shape != (64,):
            raise ValueError(f"Invalid {key} shape")
    for key in ("reports", "train_reports"):
        if bank[key].shape != (64, 4):
            raise ValueError(f"Invalid {key} shape")
    # Both questions in a context must see the same four reports in each language.
    for q in range(2):
        slots = np.arange(16)[:, None] * 4 + 2 * q + np.arange(2)
        eq(bank["questions"][slots], rows[..., q])
        eq(bank["reports"][slots], rows[..., 2:])
        eq(bank["train_reports"][slots], reports)


def _labels(index, seed):
    if index.shape != (64, 4, 2) or index.dtype.kind not in "iu":
        raise ValueError("Expected four ordered report pairs per slot")
    rng = np.random.default_rng(seed)
    # Report IDs 0 through 3 encode the facts 11, 10, 01 and 00.
    edges = np.array([[3, 2], [2, 0], [0, 1], [1, 3]])
    for context, group in enumerate(index.reshape(16, 4, 4, 2)):
        pairs = edges[rng.permutation(4)]
        first = rng.integers(2, size=4)
        expected = pairs[np.arange(4)[:, None], np.column_stack((first, 1 - first))]
        eq(group, np.broadcast_to(expected, group.shape), err_msg=f"Context {context}")
    codes = 3 - index.astype(int)
    shift = np.tile([1, 1, 0, 0], 16)
    labels = (codes >> shift[:, None, None]) & 1
    eq(labels[::2], labels[1::2])
    different = (labels[..., 0] != labels[..., 1]).reshape(16, 2, 2, 4)
    eq(different.sum(axis=1), 1)
    eq(different.sum(axis=-1), 2)
    return labels


def _direction(bank, seed=926703):
    left, right = bank["left"], bank["right"]
    if (
        left.shape != (2, 64, 2)
        or right.shape != (3, 2, 64, 2, 2)
        or left.dtype.kind not in "iu"
        or right.dtype.kind not in "iu"
    ):
        raise ValueError("Invalid two-hop experience layout")
    rng = np.random.default_rng(seed)
    keys = rng.choice(10**6, (16, 2), replace=False)
    rule = rng.integers(2, size=16)
    first = rng.integers(2, size=(2, 16))
    damaged = np.zeros((3, 2, 8), int)
    for domain in range(2):
        damaged[1, domain, rng.choice(8, size=4, replace=False)] = 1
    damage = damaged.reshape(3, 16)
    signs = np.empty((3, 2, 64), int)
    for phase, tenant, slot in np.ndindex(signs.shape):
        context = slot // 4
        eq(left[tenant, slot], keys[context])
        a, b = left[tenant, slot]
        rows = right[phase, tenant, slot]
        start = first[tenant, context]
        eq(rows[:, 0], keys[context, [start, 1 - start]])
        action = dict(rows)
        bit = rule[context] ^ tenant ^ damage[phase, context]
        eq([action[a], action[b]], [bit, 1 - bit])
        signs[phase, tenant, slot] = int(action[b]) - int(action[a])
    eq(signs[:, 0], -signs[:, 1])
    eq(signs[0], signs[2])
    eq(signs, signs[..., ::4].repeat(4, axis=-1))
    changed = signs[1, :, ::4] != signs[0, :, ::4]
    eq(changed.reshape(2, 2, 8).sum(-1), 4)
    return signs


def validate(source, bank):
    """Return training targets, fresh targets and phase-by-tenant source signs."""
    _texts(source, bank)
    train = _labels(bank["train_index"], 926701)
    test = _labels(bank["index"], 926702)
    return train, test, _direction(bank)
