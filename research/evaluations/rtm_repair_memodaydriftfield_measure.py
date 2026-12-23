"""R9277. Use a fixed exploration slot to test an apparently reliable relationship."""

import platform
import sqlite3
import sys
from pathlib import Path
from time import perf_counter_ns, process_time_ns

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodayfieldshift_measure as base
from rtm_prefix_locks import PINS
from rtm_repair_memodaytenantflip_policy import direction
from rtm_repair_memodaywal_service import Service

REG = "6f55ae31908289c0235767abbd53e0fbfb451052"
NAMES = ("measure", "score", "verify")
ARMS = ("uncertain", "randomUpdate", "mixed", "mixedUpdate", "mixedHazard")
REGIMES = ("retained", "permanent", "transient", "independent")


def file(n, label):
    if n not in range(9277, 9280) or label != NAMES[n - 9277]:
        raise ValueError("Invalid trust trajectory")
    return (
        io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaydriftfield-{label}.json"
    )


def read(n):
    return io.load(file(n, NAMES[n - 9277]), PINS[n])


def world(i):
    train, r = base.world(400 + i)
    transient = r[0].copy()
    transient[16:48] = r[1, 16:48]
    return train, np.stack([r[0], r[1], transient, r[2]])


def pick(arm, p, tie):
    if arm == 1:
        return tie[:4]
    if arm not in (0, 2, 3, 4):
        raise ValueError("Unknown policy")
    u = np.minimum(p, 1 - p)
    order = tie[np.argsort(-u[tie], kind="stable")]
    if arm == 0:
        return order[:4]
    low = order[3:][np.argmin(u[order[3:]])]
    return np.append(order[:3], low)


def revise(q, p, sites, seen, arm):
    if arm in (0, 2):
        return q
    l0 = np.where(seen, p[sites], 1 - p[sites])
    old = q[sites]
    flipped = old * (1 - l0)
    after = q.copy()
    after[sites] = flipped / ((1 - old) * l0 + flipped)
    if arm == 4:
        after = 0.02 + 0.96 * after
    return after


def step(db, past, counts, q, tie, arm):
    calls = 0

    def read_fields(sites, field):
        nonlocal calls
        raw = db.observe(2 * sites + field, fresh=True)
        calls += 1
        return np.asarray(raw) ^ past[sites]

    first = read_fields(np.arange(16), 0)
    p = counts[np.arange(16), first] / 8
    sites = pick(arm, p, tie)
    decision = ((1 - q) * p + q * (1 - p) > 0.5).astype(np.uint8)
    seen = read_fields(sites, 1)
    decision[sites] = seen
    after = revise(q, p, sites, seen, arm)
    return sites, np.concatenate([first, seen]), decision, after, calls


def measure(bank):
    past = (direction(bank)[0, 0, ::4] > 0).astype(np.uint8)
    addresses = bank["left"][0, ::2] * 2 + np.arange(32)[:, None] % 2
    shape = (64, 4, 64, 5)
    raw = {k: np.empty(shape, np.int64) for k in ("wall", "cpu")}
    raw.update(
        past=past,
        train=np.empty((64, 16, 16, 2), np.uint8),
        change=np.empty((64, 4, 64, 16, 2), np.uint8),
        ties=np.empty((64, 64, 16), np.int8),
        sequence=np.empty(shape, np.int8),
        calls=np.empty(shape, np.int8),
        sites=np.empty((*shape, 4), np.int8),
        bits=np.empty((*shape, 20), np.uint8),
        decision=np.empty((*shape, 16), np.uint8),
        prior=np.empty((*shape, 16)),
    )
    seq = np.random.default_rng(927704)
    with Service(addresses, past.repeat(2)) as db:
        for i in range(64):
            training, changes = world(i)
            for t, change in enumerate(training):
                db.stage(change.ravel())
                raw["train"][i, t] = (
                    np.asarray(db.observe(np.arange(32), fresh=True)).reshape(16, 2)
                    ^ past[:, None]
                )
            counts = base.learn(raw["train"][i])
            raw["change"][i] = changes
            tie = np.random.default_rng(9275600 + i)
            raw["ties"][i] = np.stack([tie.permutation(16) for _ in range(64)])
            for r in range(4):
                state = np.full((5, 16), 0.25)
                state[[0, 2]] = 0
                for j in range(64):
                    key = i, r, j
                    db.stage(changes[r, j].ravel())
                    raw["sequence"][key] = seq.permutation(5)
                    for arm in raw["sequence"][key]:
                        index = (*key, arm)
                        raw["prior"][index] = state[arm]
                        order = raw["ties"][i, j]
                        t, c = perf_counter_ns(), process_time_ns()
                        sites, bits, result, after, calls = step(
                            db, past, counts, state[arm], order, arm
                        )
                        state[arm] = after
                        raw["cpu"][index] = process_time_ns() - c
                        raw["wall"][index] = perf_counter_ns() - t
                        raw["sites"][index] = sites
                        raw["bits"][index] = bits
                        raw["decision"][index] = result
                        raw["calls"][index] = calls
            if i % 16 == 15:
                print("Online histories", i + 1, flush=True)
    return raw


def main(dest):
    out = dest / file(9277, "measure").name
    if out.exists() or out.with_suffix(".npz").exists():
        raise FileExistsError(out)
    io.save(
        out,
        {
            "run": 9277,
            "registration": REG,
            "sources": [PINS[9267]],
            "arms": ARMS,
            "regimes": REGIMES,
            "seeds": [9275400, 9275500, 9275600, 927704],
            "sqlite": sqlite3.sqlite_version,
            "python": platform.python_version(),
            "layout": "History, regime, step, policy. Prior before each first observation. Every policy independently obtains 16 first and four second field responses. Wall and CPU ns include selection, SQLite reads, source decisions and state update.",
        },
        measure(base.focus.read(9267)),
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) == 2 else io.ROOT)
