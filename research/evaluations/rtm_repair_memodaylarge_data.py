"""R9141. Full held-out replication for the frozen ninth-probe decision."""

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodayninth_data as prev
from rtm_prefix_locks import PINS
from rtm_repair_memodaybeliefline_policy import world
from rtm_repair_memodaywal_route import discover

REG = "a3acdb772dbe9fa736c1939ee09b3a1fdb532a44"
NAMES = ("data", "score", "verify")
SEED = 9141000
N = 4096


def file(n, label):
    if n not in range(9141, 9144) or label != NAMES[n - 9141]:
        raise ValueError("Unknown large replication stage")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaylarge-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 9141]), PINS[n])


def observe(change, order, table, plan):
    """Read the first 3+3+2 ranks, then only the optional next rank per arm."""
    rows = np.arange(len(order))[:, None, None]
    regime = np.arange(4)[None, :, None]
    case = np.arange(64)[None, None, :]
    code = np.zeros(change.shape[:-1], np.int32)
    for start, stop in ((0, 3), (3, 6), (6, 8)):
        path = code << (8 - start)
        for i in range(start, stop):
            rank = table["ranks"][path, i]
            site = order[rows, rank]
            code = (code << 1) | change[rows, regime, case, site]
    rank = plan["choice"][code]
    loc = np.nonzero(rank >= 0)
    sites = order[loc[0], rank[loc]]
    extra = np.full(rank.shape, -1, np.int8)
    extra[loc] = change[loc[:3] + (sites,)]
    return code.astype(np.uint8), extra


def replay(table, plan, seed, count):
    worlds = [world(seed + i) for i in range(count)]
    history, change = map(np.stack, zip(*worlds, strict=True))
    order = np.stack([discover(h) for h in history]).astype(np.uint8)
    code, extra = observe(change, order, table, plan)
    decision = np.round(table["posterior"][code], 12) > 0.5
    answers = np.repeat(decision[..., None, :], 5, axis=-2)
    idx = np.nonzero(extra >= 0)
    path = code[idx[:3]]
    rank = plan["choice"][path, idx[3]]
    update = plan["after"][path, rank, extra[idx]]
    answers[idx[:3] + (idx[3] + 1,)] = np.round(update, 12) > 0.5
    inv = np.argsort(order, axis=-1)
    site_actions = np.take_along_axis(answers, inv[:, None, None, None, :], axis=-1)
    miss = site_actions != change[..., None, :]
    return {
        "order": order,
        "changes": np.packbits(change, axis=-1),
        "code": code,
        "extra": extra,
        "errors": miss.sum(-1, dtype=np.uint8),
        "by_site": miss.sum(2, dtype=np.uint8),
    }


def report():
    table, plan = prev.table.read(9128), prev.read(9134)
    batches = [replay(table, plan, SEED + i, 64) for i in range(0, N, 64)]
    return {
        "run": 9141,
        "registration": REG,
        "sources": [PINS[n] for n in (9128, 9134)],
        "seed": SEED,
        "arms": prev.ARMS,
        "regimes": prev.table.REGIMES,
        "layout": "Array simulation of frozen WAL answer functions. Original site bits packed big-endian, 8-bit adaptive replies, optional replies (-1 absent) by non-stop arm, wrong site count by map and arm, total errors by site across 64 maps.",
    }, {key: np.concatenate([b[key] for b in batches]) for key in batches[0]}


if __name__ == "__main__":
    io.save(file(9141, "data"), *report())
