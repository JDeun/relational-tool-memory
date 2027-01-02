"""Simulated switches with real, delayed observations of four local tokenizers."""

import numpy as np
from rtm_revive_tool import LEFT, PROBE, RIGHT, call, table


def likelihood(h, y):
    """Likelihood of an entire frame, retaining coincident masks with multiplicity."""
    last = h[:, -1]
    scores = [(h[:, -j] == y).all(axis=1) for j in range(1, 5)]
    for j in range(2, 5):
        n = np.zeros(len(h), dtype=float)
        for mask in range(16):
            world = (h[:, -j] & mask) | (last & (15 - mask))
            n += (world == y).all(axis=1)
        scores.append(n / 16)
    return np.column_stack([*scores, np.full(len(h), 1 / 65536)])


def kinds(h, y):
    q = likelihood(h, y)
    return np.select(
        [q[:, 0] > 0, q[:, 1:4].sum(1) > 0, q[:, 4:7].sum(1) > 0],
        ["stay", "return", "partial"],
        "novel",
    ).tolist()


def generate(repeat, test):
    """Only the evaluator knows schedules and local edits."""
    if repeat not in (0, 1):
        raise ValueError("repeat")
    rows, ticks = (96, 16) if test else (256, 12)
    rng = np.random.default_rng((509102001 if test else 509101001) + repeat)
    transition = np.array(
        [
            [60, 4, 3, 3, 4, 3, 3, 20],
            [8, 32, 20, 10, 4, 3, 3, 20],
            [5, 2, 2, 1, 30, 25, 15, 20],
        ]
    )
    assert np.all(transition.sum(1) == 100)
    switch = np.zeros((rows, ticks), bool)
    if test:
        for i in range(1, rows, 2):
            switch[i, rng.choice(ticks, 4, replace=False)] = True
    stream = rng.integers(0, 16, (rows, 4 + ticks, 4))
    state = rng.integers(0, 3, rows)
    for t in range(ticks):
        if t:
            state = (state + (rng.random(rows) < 0.15) * rng.integers(1, 3, rows)) % 3
        k = (rng.integers(100, size=(rows, 1)) >= transition[state].cumsum(1)).sum(1)
        step = t + 4
        for j in range(4):
            stream[k == j, step] = stream[k == j, step - j - 1]
        mask = rng.integers(0, 16, (rows, 1))
        for j in range(4, 7):
            hit = k == j
            stream[hit, step] = (stream[hit, step - (j - 2)] & mask[hit]) | (
                stream[hit, step - 1] & (15 - mask[hit])
            )
        ids = np.flatnonzero(switch[:, t])
        slot = rng.integers(0, 4, len(ids))
        stream[ids, step, slot] = (
            stream[ids, step, slot] + rng.integers(1, 16, len(ids))
        ) % 16
    return stream, switch


def encode(codes, text):
    # Exact inverse from observed pieces. An ambiguous interface would invalidate the trial.
    inverse = {out: i for i, out in enumerate(table(text))}
    if len(inverse) != 16:
        raise RuntimeError("ambiguous observation")
    return np.array(
        [inverse[call(int(i), text)] for i in codes.flat], dtype=int
    ).reshape(codes.shape)


def seen(stream):
    """Parallel teacher-forced timeline, one row per decision. No future frame in H."""
    log = encode(stream, PROBE)
    ticks = log.shape[1] - 4
    history = np.stack([log[:, j : j + ticks] for j in range(4)], axis=2)
    return history.reshape(-1, 4, 4).copy(), log[:, 4:].reshape(-1, 4).copy()


def packed(h):
    if (
        h.ndim != 3
        or h.shape[1:] != (4, 4)
        or not np.issubdtype(h.dtype, np.integer)
        or np.any((h < 0) | (h > 15))
    ):
        raise ValueError("expected 4x4 snapshots")
    a = h.reshape(len(h), 16)
    return (a[:, ::2] * 16 + a[:, 1::2]).astype(np.uint8)


def unpacked(raw):
    if raw.shape[1:] != (8,) or raw.dtype != np.uint8:
        raise ValueError("expected eight bytes")
    return np.stack([raw >> 4, raw & 15], axis=-1).reshape(-1, 4, 4).astype(int)


def pair(v):
    return v[..., 0] * 16 + v[..., 1]


def truth(configs):
    return 16 * encode(configs[:, 0], LEFT) + encode(configs[:, 1], RIGHT)


def retained(h, y, rows, ticks, advantage):
    """At most four unique frames. Store prior values and four signed scores.

    All counters are recomputed from earlier feedback only. A gap against copying the
    most recent frame measures whether reuse would have avoided endpoint mistakes.
    """
    now = h.reshape(rows, ticks, 4, 4)
    after = y.reshape(rows, ticks, 4)
    result = np.empty_like(now)
    for i in range(rows):
        bank = []
        for j in range(ticks + 4):
            if j >= 4:
                snapshot = [k for k, _ in bank]
                result[i, j - 4] = [snapshot[0]] * (4 - len(bank)) + snapshot
            v = tuple(now[i, 0, j] if j < 4 else after[i, j - 4])
            if bank and advantage:

                def matches(key, v=v):
                    return sum(a == b for a, b in zip(key, v, strict=True))

                baseline = matches(bank[-1][0])
                for entry in bank:
                    entry[1] = max(
                        -128, min(127, entry[1] + matches(entry[0]) - baseline)
                    )
            value = 0
            for n, (candidate, score) in enumerate(bank):
                if v == candidate:
                    value = score
                    del bank[n]
                    break
            if len(bank) == 4:
                victim = min(range(4), key=lambda n: bank[n][1]) if advantage else 0
                del bank[victim]
            bank.append([v, value])
    return result.reshape(-1, 4, 4)
