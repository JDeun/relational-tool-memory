"""R8677. Paired order streams with a temporary reversal in record reliability."""

import sqlite3
from contextlib import closing

import numpy as np
import rtm_repair_memodayepisode_data as episode
import rtm_repair_memodayepisode_sql as archive
import rtm_repair_memodayprior_service as recheck

_STREAM = (128, 64, 8)
_SHAPE = (2, *_STREAM)


def _archive(prompt, seeds):
    """Give each notice two fresh SQL records per stream, in arrival order."""
    order = episode.permutation()
    panels = [archive.generate(seed, order) for seed in seeds]
    if any(panel["histCalls"] != 8192 for panel in panels):
        raise ValueError("Incomplete SQL archive")
    # Stable sorting assigns columns 2*s and 2*s+1 to stream s for every
    # notice. A panel covers 16 streams and none of its records is recycled.
    column = np.empty_like(prompt)
    column.flat[np.argsort(prompt.ravel(), kind="stable")] = np.tile(
        np.arange(256), 256
    )
    return tuple(
        np.concatenate([panel[key] for panel in panels], axis=1)[prompt, column]
        for key in ("histFlags", "histDates", "histDay")
    )


def _pair(field):
    return np.stack((field, field))


def generate(seed):
    """Keep the audit schedule and all true outcomes private in both regimes."""
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)):
        raise TypeError("Expected an integer seed")
    source, *panels = np.random.SeedSequence(seed).spawn(9)
    rng = np.random.default_rng(source)
    seeds = [int(p.generate_state(1, dtype=np.uint64)[0]) for p in panels]
    if len(set(seeds)) != 8:
        raise RuntimeError("Repeated archive seed")
    pool = np.tile(np.arange(256, dtype=np.int64), 2)
    prompt = np.stack([rng.permutation(pool) for _ in range(128)]).reshape(_STREAM)
    prior, offers, correct = _archive(prompt, seeds)
    current = rng.integers(2, size=(*_STREAM, 2), dtype=np.int64)
    promise = rng.integers(8, size=_STREAM, dtype=np.int64)
    standard = (promise + rng.integers(1, 8, size=_STREAM, dtype=np.int64)) % 8

    high = rng.random(_STREAM) < 0.5
    risk = np.where(high, 0.45, 0.05)
    previous = rng.random((*_STREAM, 16)) < risk[..., None]
    start = rng.integers(8, 16, size=128, dtype=np.int64)
    end = rng.integers(40, 48, size=128, dtype=np.int64)
    step = np.arange(64)
    window = ((start[:, None] <= step) & (step < end[:, None]))[..., None]
    draw = rng.random(_STREAM)
    damaged = np.stack((draw < risk, draw < np.where(window, 0.5 - risk, risk)))
    other = offers.sum(axis=-1) - correct
    return (
        {
            "prompt": _pair(prompt),
            "current": _pair(current),
            "prior": _pair(prior),
            "dates": _pair(np.stack((promise, standard), axis=-1)),
            "offers": _pair(offers),
            "receipt": np.where(damaged, other, correct),
            "count": _pair(previous.sum(axis=-1, dtype=np.int64)),
        },
        {
            "correct": _pair(correct),
            "error": _pair(rng.random(_STREAM) < 0.2),
            "damaged": damaged,
            "high": _pair(high),
            "start": start,
            "end": end,
            # Index by collection step. Consumers release the result at step + 2.
            "audit": rng.integers(8, size=(128, 64), dtype=np.int64),
        },
    )


def observe(mask, public, private):
    """Run one R8674 read-only SQL recheck per selected policy and order."""
    selected = np.asarray(mask)
    if (
        selected.dtype != bool
        or selected.ndim != 5
        or not len(selected)
        or selected.shape[1:] != _SHAPE
    ):
        raise ValueError("Expected a nonempty policy axis of Boolean selections")
    if np.any(selected.sum(axis=-1) > 2):
        raise ValueError("At most two checks are permitted per eight arrivals")
    offers = np.asarray(public["offers"])
    correct = np.asarray(private["correct"])
    error = np.asarray(private["error"])
    if (
        offers.dtype != np.int64
        or offers.shape != (*_SHAPE, 2)
        or np.any((offers < 0) | (offers >= 8))
        or np.any(offers[..., 0] == offers[..., 1])
    ):
        raise ValueError("Expected distinct prior date codes in [0, 7]")
    if (
        correct.dtype != np.int64
        or correct.shape != _SHAPE
        or not (offers == correct[..., None]).any(axis=-1).all()
    ):
        raise ValueError("Each archived date must match a prior candidate")
    if error.dtype != bool or error.shape != _SHAPE:
        raise ValueError("Expected one Boolean reporting error flag per order")

    observed = np.full(selected.shape, -1, dtype=np.int64)
    calls = np.zeros(selected.shape[:2], dtype=np.int64)
    accounts = np.flatnonzero(selected.any(axis=0)).tolist()
    candidates = offers.reshape(-1, 2)
    with closing(sqlite3.connect(":memory:")) as db:
        recheck._provision(db, accounts, candidates, correct.ravel(), error.ravel())
        if db.execute("PRAGMA query_only").fetchone() != (1,):
            raise RuntimeError("Could not seal the recheck ledger")
        for policy, account in np.argwhere(
            selected.reshape(len(selected), -1)
        ).tolist():
            row = db.execute(recheck._QUERY, (account,)).fetchone()
            calls[policy, account // correct[0].size] += 1
            if row is None or row[0] not in candidates[account]:
                raise RuntimeError("Missing or invalid archived date")
            observed[policy].flat[account] = row[0]
    if not np.array_equal(calls, selected.sum(axis=(2, 3, 4))) or not np.array_equal(
        observed >= 0, selected
    ):
        raise AssertionError("Recheck budget or visibility mismatch")
    return observed, calls
