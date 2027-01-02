"""Disjoint training and evaluation compression receipts."""

import numpy as np
import switch_direct
from switch_corpus import measurements

KS = np.array([8, 16, 32, 64])
SEEDS = {"a": 490101001, "b": 490201001}


def assemble(records, previous, questions):
    n = len(records)
    assert records.shape == (n, 2, 2, 4)
    past = records[np.arange(n)[:, None], np.arange(2), previous, 0]
    now = records[:, [0, 1], np.array([[0, 0], [0, 1], [1, 0], [1, 1]])]
    x = now[..., :3].copy()
    x[:, :, :, 0] = past[:, None, :]
    y = now[..., 3]
    benefit = KS[questions[:, None, :] % 4] * y - 1024
    return x, benefit > 0, y


def build(rng, group, n):
    rows = [group[i] for i in rng.choice(len(group), size=2 * n, replace=False)]
    ids = [[r["name"], r["offset"]] for r in rows]
    measurements_by_strategy = np.array(
        [[measurements(r["block"], active) for active in (False, True)] for r in rows]
    ).reshape(n, 2, 2, 4)
    previous = rng.integers(2, size=(n, 2))
    q = np.stack([rng.permutation(np.arange(n) % 4) + 4 * j for j in (0, 1)], axis=1)
    x, truth, y = assemble(measurements_by_strategy, previous, q)
    return (
        x,
        truth,
        y,
        q,
        {
            "ids": ids,
            "measurements": measurements_by_strategy,
            "previous": previous,
            "q": q,
        },
    )


def receipts(train, held):
    x, _, y, _, _ = train
    # Taking just 00 and 11 avoids counting a single receipt twice.
    state = switch_direct.fit(x[:, [0, 3]].reshape(-1, 3), y[:, [0, 3]].ravel())
    u, _, _, q, _ = held
    k = np.broadcast_to(KS[q % 4][:, None, :], u.shape[:-1])
    return {
        mode: switch_direct.predict(u.reshape(-1, 3), k.ravel(), state, mode).reshape(
            k.shape
        )
        for mode in ("full", "history", "recent")
    }


def choose(n):
    # Per world, one pre-specified starting condition for exchange.
    idx = np.arange(n)
    original = idx % 4
    alt = original[:, None] ^ np.array([2, 1])
    donor = (idx + 1) % n
    return idx, original, alt, donor
