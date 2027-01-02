"""R8674–8676. Old orders with uncertain records and budgeted SQL rechecks."""

import sqlite3
from contextlib import closing

import numpy as np
import rtm_repair_memodayepisode_data as episode
import rtm_repair_memodayepisode_sql as archive
import rtm_repair_memodayhazard_service as hazard

_SHAPE = (2, 512, 8)


def generate(seed=867401, archive_seed=867402):
    """Assign a different archived order to each occurrence of a displayed notice."""
    requests, hidden = hazard.generate(seed)
    records = archive.generate(archive_seed, episode.permutation())
    prompt = requests["prompt"]
    if records["histCalls"] != prompt.size or any(
        not np.all(np.bincount(env.ravel(), minlength=256) == 16) for env in prompt
    ):
        raise ValueError("Expected sixteen separate orders per notice and environment")
    # Stable sorting preserves arrival order within a notice. The two environments
    # receive disjoint archive columns 0..15 and 16..31, respectively.
    column = np.empty_like(prompt)
    column.flat[np.argsort(prompt.ravel(), kind="stable")] = np.tile(np.arange(32), 256)
    prior = records["histFlags"][prompt, column]
    offers = records["histDates"][prompt, column]
    correct = records["histDay"][prompt, column]
    history = requests["history"]
    damaged = history[..., -1] != hidden["channel"]
    other = np.where(correct == offers[..., 0], offers[..., 1], offers[..., 0])
    return (
        {
            "prompt": prompt,
            "dates": requests["dates"],
            "current": hidden["status"],
            "repairs": (np.diff(history, axis=-1) != 0).astype(np.int64),
            "prior": prior,
            "offers": offers,
            "receipt": np.where(damaged, other, correct),
        },
        {"correct": correct, "error": hidden["error"]},
    )


# A recheck consults the original SQL record, independent of any damage to its
# public copy. Policies checking the same order share the same reporting error.
_QUERY = """
SELECT CASE WHEN error = 0 THEN correct
            WHEN correct = promise THEN standard ELSE promise END
FROM ledger WHERE account = ?
"""


def _provision(db, accounts, offers, correct, error):
    with db:
        db.execute(
            """CREATE TABLE ledger (
                account INTEGER PRIMARY KEY, promise INTEGER NOT NULL,
                standard INTEGER NOT NULL, correct INTEGER NOT NULL,
                error INTEGER NOT NULL)"""
        )
        db.executemany(
            "INSERT INTO ledger VALUES (?, ?, ?, ?, ?)",
            (
                (i, *offers[i].tolist(), int(correct[i]), int(error[i]))
                for i in accounts
            ),
        )
    db.execute("PRAGMA query_only = ON")


def observe(mask, public, private):
    """Query only preselected old orders, counting each policy's calls separately."""
    selected = np.asarray(mask)
    if selected.dtype != bool or selected.shape != (5,) + _SHAPE:
        raise ValueError("Expected Boolean selections for five policies")
    if np.any(selected.sum(axis=-1) > 2):
        raise ValueError("At most two checks are permitted per eight orders")
    offers = np.asarray(public["offers"])
    correct = np.asarray(private["correct"])
    error = np.asarray(private["error"])
    if (
        offers.dtype != np.int64
        or offers.shape != _SHAPE + (2,)
        or np.any((offers < 0) | (offers >= 8))
        or np.any(offers[..., 0] == offers[..., 1])
    ):
        raise ValueError("Expected distinct prior date codes in [0, 7]")
    if (
        correct.dtype != np.int64
        or correct.shape != _SHAPE
        or not np.all((offers == correct[..., None]).any(axis=-1))
    ):
        raise ValueError("Each archived date must match a prior candidate")
    if error.dtype != bool or error.shape != _SHAPE:
        raise ValueError("Expected one Boolean error flag per order")

    observed = np.full(selected.shape, -1, dtype=np.int64)
    calls = np.zeros(selected.shape[:2], dtype=np.int64)
    accounts = np.flatnonzero(selected.any(axis=0)).tolist()
    candidates = offers.reshape(-1, 2)
    with closing(sqlite3.connect(":memory:")) as db:
        _provision(db, accounts, candidates, correct.ravel(), error.ravel())
        for policy, account in np.argwhere(selected.reshape(5, -1)).tolist():
            row = db.execute(_QUERY, (account,)).fetchone()
            calls[policy, account // (_SHAPE[1] * _SHAPE[2])] += 1
            if row is None or row[0] not in candidates[account]:
                raise RuntimeError("Missing or invalid archived date")
            observed[policy].flat[account] = row[0]
    if not np.array_equal(calls, selected.sum(axis=(-2, -1))) or not np.array_equal(
        observed >= 0, selected
    ):
        raise AssertionError("Archive recheck budget or visibility mismatch")
    return observed, calls
