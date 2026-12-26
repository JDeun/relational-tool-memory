"""R9274. Probe a second field only where joint history leaves competing causes."""

import platform
import sqlite3
import sys
from pathlib import Path
from time import perf_counter_ns, process_time_ns

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodayfocuspair_data as focus
from rtm_prefix_locks import PINS
from rtm_repair_memodaytenantflip_policy import direction
from rtm_repair_memodaywal_service import Service

REG = "5edc6078b177e3684209279001b5f42013960557"
NAMES = ("measure", "score", "verify")
ARMS = ("random", "first", "uncertain", "mixed", "hold", "copy", "history", "full")
REGIMES = ("retained", "partial", "independent")


def file(n, label):
    if n not in range(9274, 9277) or label != NAMES[n - 9274]:
        raise ValueError("Unknown field experiment")
    return (
        io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayfieldshift-{label}.json"
    )


def read(n):
    return io.load(file(n, NAMES[n - 9274]), PINS[n])


def world(i):
    rng = np.random.default_rng(9275000 + i)
    counts = np.array([[1, 7], [7, 1], [1, 1], [4, 4]])[
        rng.permutation(np.repeat(np.arange(4), 4))
    ]
    history = np.empty((16, 16, 2), np.uint8)
    for site, row in enumerate(counts):
        first = rng.permutation(np.repeat([0, 1], 8))
        history[:, site, 0] = first
        for t in (0, 1):
            history[first == t, site, 1] = rng.permutation(np.arange(8) < row[t])
    rng = np.random.default_rng(9275100 + i)
    first = rng.integers(2, size=(64, 16))
    draw = rng.integers(8, size=(64, 16))
    flip = rng.permutation(16)[:4]
    p = counts[np.arange(16), first]
    partial = p.copy()
    partial[:, flip] = 8 - p[:, flip]
    changes = np.empty((3, 64, 16, 2), np.uint8)
    changes[..., 0] = first
    changes[..., 1] = draw < np.stack([p, partial, np.full_like(p, 4)])
    return history, changes


def learn(train):
    if (
        train.shape != (16, 16, 2)
        or not np.isin(train, (0, 1)).all()
        or not (train[..., 0].sum(0) == 8).all()
    ):
        raise ValueError("Expected eight past observations per first-field value")
    return np.stack(
        [np.sum((train[..., 0] == v) & (train[..., 1] == 1), axis=0) for v in (0, 1)],
        axis=-1,
    )


def choose(counts, first, tie, arm):
    posterior = counts[np.arange(16), first]
    uncertain = np.minimum(posterior, 8 - posterior)

    def top(priority, pool):
        return pool[np.argsort(-priority[pool].astype(int), kind="stable")]

    if arm == 0:
        selected = tie[:4]
    elif arm == 1:
        selected = top(first, tie)[:4]
    elif arm == 2:
        selected = top(uncertain, tie)[:4]
    elif arm == 3:
        a = top(uncertain, tie)[:2]
        rest = tie[(tie != a[0]) & (tie != a[1])]
        selected = np.concatenate([a, top(-uncertain, rest)[:2]])
    else:
        raise ValueError("Unexpected policy")
    return selected, (posterior > 4).astype(np.uint8)


def execute(db, past, counts, tie, arm):
    calls = 0

    def probe(sites, field):
        nonlocal calls
        replies = db.observe(2 * sites + field, fresh=True)
        calls += 1
        return np.asarray(replies) ^ past[sites]

    first = probe(np.arange(16), 0)
    sites, result = choose(counts, first, tie, arm)
    answers = probe(sites, 1)
    result[sites] = answers
    return sites, np.concatenate([first, answers]), result, calls


def measure(bank):
    past = (direction(bank)[0, 0, ::4] > 0).astype(np.uint8)
    addresses = bank["left"][0, ::2] * 2 + np.arange(32)[:, None] % 2
    shape = (64, 3, 64, 4)
    raw = {key: np.empty(shape, np.int64) for key in ("cpu", "wall")}
    raw.update(
        past=past,
        train=np.empty((64, 16, 16, 2), np.uint8),
        change=np.empty((64, 3, 64, 16, 2), np.uint8),
        ties=np.empty((64, 64, 16), np.int8),
        sequence=np.empty(shape, np.int8),
        calls=np.empty(shape, np.int8),
        sites=np.empty((*shape, 4), np.int8),
        bits=np.empty((*shape, 20), np.uint8),
        decision=np.empty((64, 3, 64, 8, 16), np.uint8),
        full=np.empty((64, 3, 64, 16), np.uint8),
    )
    seq = np.random.default_rng(927504)
    with Service(addresses, past.repeat(2)) as db:
        for i in range(64):
            training, changes = world(i)
            for t, change in enumerate(training):
                db.stage(change.ravel())
                raw["train"][i, t] = (
                    np.asarray(db.observe(np.arange(32), fresh=True)).reshape(16, 2)
                    ^ past[:, None]
                )
            counts = learn(raw["train"][i])
            raw["change"][i] = changes
            tie = np.random.default_rng(9275200 + i)
            raw["ties"][i] = np.stack([tie.permutation(16) for _ in range(64)])
            for r, j in np.ndindex(3, 64):
                key = i, r, j
                db.stage(changes[r, j].ravel())
                raw["sequence"][key] = seq.permutation(4)
                for arm in raw["sequence"][key]:
                    index = (*key, arm)
                    order = raw["ties"][i, j]
                    t, c = perf_counter_ns(), process_time_ns()
                    sites, bits, result, calls = execute(db, past, counts, order, arm)
                    raw["cpu"][index] = process_time_ns() - c
                    raw["wall"][index] = perf_counter_ns() - t
                    raw["bits"][index] = bits
                    raw["sites"][index] = sites
                    raw["decision"][index] = result
                    raw["calls"][index] = calls
                first = raw["bits"][key][0, :16]
                full = np.asarray(db.observe(np.arange(1, 32, 2), fresh=True)) ^ past
                raw["full"][key] = full
                raw["decision"][key][4:] = np.stack(
                    (
                        np.zeros_like(first),
                        first,
                        counts[np.arange(16), first] > 4,
                        full,
                    )
                )
            if i % 16 == 15:
                print("Field histories", i + 1, flush=True)
    return raw


def main(dest):
    out = dest / file(9274, "measure").name
    if out.exists() or out.with_suffix(".npz").exists():
        raise FileExistsError(out)
    io.save(
        out,
        {
            "run": 9274,
            "registration": REG,
            "sources": [PINS[9267]],
            "arms": ARMS,
            "regimes": REGIMES,
            "seeds": [9275000, 9275100, 9275200, 927504],
            "sqlite": sqlite3.sqlite_version,
            "python": platform.python_version(),
            "layout": "History / regime / map / policy. Each measured policy obtains first evidence on all 16 then four fresh second observations. Elapsed and CPU ns for selection plus actual reads. Full second-field diagnostic queried afterwards.",
        },
        measure(focus.read(9267)),
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) == 2 else io.ROOT)
