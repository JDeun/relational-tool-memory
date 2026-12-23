"""R8664–8666. Historical carrier assignments and budgeted noisy interventions."""

import sqlite3
from contextlib import closing

import numpy as np

_SHAPE = (2, 512, 8)


def generate(seed):
    """Simulate independent accounts. Only the second environment reverses risk."""
    rng = np.random.default_rng(seed)
    pool = np.tile(np.arange(256, dtype=np.int64), 16)
    prompt = np.stack([rng.permutation(pool) for _ in range(2)]).reshape(_SHAPE)
    risk = rng.choice([0.05, 0.45], size=_SHAPE)
    first = rng.integers(2, size=_SHAPE + (1,), dtype=np.int64)
    switches = rng.random(_SHAPE + (16,)) < risk[..., None]
    history = (
        np.cumsum(np.concatenate((first, switches), axis=-1), axis=-1, dtype=np.int64)
        % 2
    )
    current = risk.copy()
    current[1] = np.where(risk[1] == 0.05, 0.45, 0.05)
    channel = history[..., -1] ^ (rng.random(_SHAPE) < current)
    status = rng.integers(2, size=_SHAPE + (2,), dtype=np.int64)
    changes = np.where(channel[..., None] == 0, status, status[..., ::-1])
    promise = rng.integers(8, size=_SHAPE, dtype=np.int64)
    standard = (promise + rng.integers(1, 8, size=_SHAPE, dtype=np.int64)) % 8
    error = rng.random(_SHAPE) < 0.20
    return (
        {
            "prompt": prompt,
            "history": history,
            "changes": changes,
            "dates": np.stack((promise, standard), axis=-1),
        },
        {"risk": risk, "status": status, "channel": channel, "error": error},
    )


# Toggle only the carrier. Compare both SKU readings before and after the
# intervention, then apply the account's shared reporting error to the responder.
_QUERY = """
SELECT CASE WHEN error THEN 1 - sku ELSE sku END
FROM scenario CROSS JOIN (SELECT 0 AS sku UNION ALL SELECT 1)
WHERE account = ?
  AND (CASE WHEN sku = carrier_sku THEN carrier ELSE warehouse END)
   <> (CASE WHEN sku = carrier_sku THEN 1 - carrier ELSE warehouse END)
"""


def _provision(db, accounts, channel, status, error):
    with db:
        db.execute(
            """CREATE TABLE scenario (
                account INTEGER PRIMARY KEY, carrier_sku INTEGER NOT NULL,
                carrier INTEGER NOT NULL, warehouse INTEGER NOT NULL,
                error INTEGER NOT NULL)"""
        )
        db.executemany(
            "INSERT INTO scenario VALUES (?, ?, ?, ?, ?)",
            (
                (i, int(channel[i]), *status[i].tolist(), int(error[i]))
                for i in accounts
            ),
        )
    db.execute("PRAGMA query_only = ON")


def observe(mask, private):
    """Issue one SQL intervention per selected policy and account, with no caching."""
    selected = np.asarray(mask)
    if selected.shape != (6,) + _SHAPE or selected.dtype != bool:
        raise ValueError(
            "Expected Boolean decisions for six policies and two environments"
        )
    if np.any(selected.sum(axis=-1) > 2):
        raise ValueError("At most two probes are allowed per eight arrivals")
    channel, status, error = (
        np.asarray(private[key]) for key in ("channel", "status", "error")
    )
    for field, shape in ((channel, _SHAPE), (status, _SHAPE + (2,))):
        if (
            field.shape != shape
            or field.dtype != np.int64
            or not np.isin(field, (0, 1)).all()
        ):
            raise ValueError("Expected binary int64 channels and status flags")
    if error.shape != _SHAPE or error.dtype != bool:
        raise ValueError("Expected a Boolean reporting error flag for each order")

    observed = np.full(selected.shape, -1, dtype=np.int64)
    calls = np.zeros(selected.shape[:2], dtype=np.int64)
    accounts = np.flatnonzero(selected.any(axis=0)).tolist()
    with closing(sqlite3.connect(":memory:")) as db:
        _provision(db, accounts, channel.ravel(), status.reshape(-1, 2), error.ravel())
        for policy, env, group, arrival in np.argwhere(selected).tolist():
            account = (env * _SHAPE[1] + group) * _SHAPE[2] + arrival
            rows = db.execute(_QUERY, (account,)).fetchall()
            calls[policy, env] += 1
            if rows not in ([(0,)], [(1,)]):
                raise RuntimeError("Expected exactly one responding SKU")
            observed[policy, env, group, arrival] = rows[0][0]
    if not np.array_equal(calls, selected.sum(axis=(-2, -1))) or not np.array_equal(
        observed >= 0, selected
    ):
        raise AssertionError("Intervention count or visibility mismatch")
    return observed, calls
