"""R8935. Allocate matched SQL checks from public histories and report scores."""

import sqlite3
from contextlib import closing

import numpy as np
import rtm_repair_memodayimpact_data as data
import rtm_repair_memodaytransfer_service as service
from rtm_repair_memodaynotice_extra import route

SEED, TIES = 893401, 893402
STRATEGIES = ("history", "first", "random", "all")


def _calls(uncertain, tie, gap):
    """Lock every block's three calls before the first diagnostic query."""
    calls = np.zeros((2, 4, 64), dtype=np.int64)
    priority = ~uncertain
    for model in range(2):
        keys = (
            (tie, priority),
            (tie, -gap[model, :, 0], priority),
            (tie,),
            (tie, -gap[model].sum(1), priority),
        )
        for k, fields in enumerate(keys):
            order = np.lexsort(tuple(x.reshape(8, 8) for x in fields))
            selected = order[:, :3] + np.arange(8)[:, None] * 8
            calls[model, k, selected] = 1
    return calls


def _observe(db, calls, error_rank):
    """Execute one diagnostic for each checked policy, returning noisy replies only."""
    ids = np.flatnonzero(calls)
    if len(ids) != 24 or not (calls.reshape(8, 8).sum(1) == 3).all():
        raise ValueError("Expected three checks per block")
    flip = np.zeros(64, dtype=bool)
    flip[ids[np.argsort(error_rank[ids])[:6]]] = True
    observed = np.full((64, 3), -1, dtype=np.int64)
    for i in ids.tolist():
        reply = db.execute(service._PROBE, (i,)).fetchone()
        if reply is None:
            raise ValueError("Missing diagnostic order")
        a, b, answer = reply
        if a == b or answer not in (a, b):
            raise ValueError("Invalid diagnostic order")
        observed[i] = a, b, a + b - answer if flip[i] else answer
    return observed


def generate(plain, worlds=128, *, seed=SEED, ties=TIES):
    """Share worlds and ranks across strategies, never their probe responses."""
    if (
        plain.shape != (2, 64, 4, 2)
        or plain.dtype.kind != "f"
        or not np.isfinite(plain).all()
    ):
        raise ValueError("Expected finite paired report scores for both models")
    if not isinstance(worlds, (int, np.integer)) or worlds < 1:
        raise ValueError("Expected a positive world count")
    scores = np.tanh(plain.astype(np.float64, copy=False))
    gap = np.abs(scores[..., 0] - scores[..., 1])
    seeds = np.random.default_rng(seed).integers(1, 2**31, size=worlds)
    rng = np.random.default_rng(ties)
    histories = np.empty((worlds, 64, 2, 3), dtype=np.int64)
    changed = np.empty((worlds, 64), dtype=np.int64)
    tie = np.empty_like(changed)
    error_rank = np.empty_like(changed)
    calls = np.empty((2, worlds, 4, 64), dtype=np.int64)
    observed = np.empty((*calls.shape, 3), dtype=np.int64)
    group = np.empty_like(calls)
    choice = np.empty_like(calls)
    for w, world in enumerate(seeds):
        tie[w] = rng.permutation(64)
        error_rank[w] = rng.permutation(64)
        with closing(sqlite3.connect(":memory:")) as db:
            service._install(db, world)
            histories[w] = np.asarray(db.execute(service._HISTORY).fetchall()).reshape(
                64, 2, 3
            )
            changed[w] = np.asarray(db.execute(service._CHANGED).fetchall()).reshape(64)
            b = histories[w, :, :, 1] == histories[w, :, :, 2]
            uncertain = (changed[w] == 1) | (b[:, 0] != b[:, 1])
            calls[:, w] = _calls(uncertain, tie[w], gap)
            group[:, w] = np.where(calls[:, w], 0, np.where(uncertain, 1, 2))
            for m, k in np.ndindex(2, 4):
                panel = calls[m, w, k]
                replies = _observe(db, panel, error_rank[w])
                observed[m, w, k] = replies
                choice[m, w, k] = route(histories[w], panel, replies)
    return {
        "seeds": seeds,
        "histories": histories,
        "changed": changed,
        "tie": tie,
        "errorRank": error_rank,
        "calls": calls,
        "observed": observed,
        "group": group,
        "choice": choice,
    }


def report():
    return {
        "run": 8935,
        "registration": data.REG,
        "sources": [data.PINS[8934]],
        "seeds": [SEED, TIES],
        "strategies": STRATEGIES,
        "layout": (
            "Model, world, strategy, policy. Each strategy executes three SQL checks "
            "per eight policies, reversing the six checked replies with lowest error "
            "ranks. Unchecked replies are -1. Groups are checked, uncertain and stable. "
            "Only the all strategy uses scores from requests after the first."
        ),
    }, generate(data.read(8934)["plain"])


if __name__ == "__main__":
    data.io.save(data.file(8935, "extra"), *report())
