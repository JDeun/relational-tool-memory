"""Two historical deliveries with independent or shared reporting errors."""

import sqlite3
from contextlib import closing

import numpy as np
import rtm_repair_memodayepisode_sql as archive
import rtm_repair_memodayprior_service as recheck

_SHAPE = (256, 32)


def generate(seed, perm):
    """Share the two clean ledgers across worlds, changing only B's errors."""
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)):
        raise TypeError("Expected an integer seed")
    first, second, noise = np.random.SeedSequence(seed).spawn(3)
    seeds = [int(s.generate_state(1, dtype=np.uint64)[0]) for s in (first, second)]
    if seeds[0] == seeds[1]:
        raise RuntimeError("Repeated archive seed")
    records = [archive.generate(s, perm) for s in seeds]

    def stack(key):
        return np.stack([record[key] for record in records])

    calls = stack("histCalls")
    if not np.all(calls == 8192):
        raise RuntimeError("Incomplete SQL archive")
    flags, offers, truth = stack("histFlags"), stack("histDates"), stack("histDay")
    rng = np.random.default_rng(noise)
    a, b = rng.random((2, *_SHAPE)) < 0.20
    error = np.array([[a, b], [a, a]])
    other = offers.sum(axis=-1) - truth
    return {
        "flags": flags,
        "offers": offers,
        "received": np.where(error, other, truth),
        "calls": calls,
    }, {
        "truth": truth,
        "error": error,
        "recheckError": rng.random(_SHAPE) < 0.08,
    }


def observe(mask, public, private):
    """Recheck only record A, with one common noisy reply per notice and account."""
    selected = np.asarray(mask)
    if (
        selected.dtype != bool
        or selected.ndim != 4
        or not len(selected)
        or selected.shape[1:] != (2, *_SHAPE)
        or not np.all(selected.reshape(-1, 8).sum(1) == 2)
    ):
        raise ValueError("Select exactly two accounts per consecutive group of eight")
    offers = np.asarray(public["offers"])
    truth = np.asarray(private["truth"])
    error = np.asarray(private["recheckError"])
    if (
        offers.shape != (2, *_SHAPE, 2)
        or offers.dtype != np.int64
        or np.any((offers[0] < 0) | (offers[0] > 7))
        or truth.shape != (2, *_SHAPE)
        or truth.dtype != np.int64
        or np.any((offers[0] == truth[0, ..., None]).sum(-1) != 1)
        or error.shape != _SHAPE
        or error.dtype != bool
    ):
        raise ValueError("Malformed A ledger or reporting errors")

    observed = np.full(selected.shape, -1, dtype=np.int64)
    calls = np.zeros(selected.shape[:2], dtype=np.int64)
    accounts = np.flatnonzero(selected.any(axis=(0, 1))).tolist()
    candidates = offers[0].reshape(-1, 2)
    with closing(sqlite3.connect(":memory:")) as db:
        recheck._provision(db, accounts, candidates, truth[0].ravel(), error.ravel())
        if db.execute("PRAGMA query_only").fetchone() != (1,):
            raise RuntimeError("Could not seal A ledger")
        for policy, env, account in np.argwhere(
            selected.reshape(len(selected), 2, -1)
        ).tolist():
            row = db.execute(recheck._QUERY, (account,)).fetchone()
            calls[policy, env] += 1
            if row is None or row[0] not in candidates[account]:
                raise RuntimeError("Missing or invalid A receipt")
            observed[policy, env].flat[account] = row[0]
    if not np.all(calls == 2048) or not np.array_equal(observed >= 0, selected):
        raise AssertionError("Recheck budget or visibility mismatch")
    return observed, calls
