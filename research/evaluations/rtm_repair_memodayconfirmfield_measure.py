"""R9280. Corroborate a reversal before replacing a previously reliable source."""

import platform
import sqlite3
import sys
from pathlib import Path
from time import perf_counter_ns, process_time_ns

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaydriftfield_measure as prev
from rtm_prefix_locks import PINS
from rtm_repair_memodaytenantflip_policy import direction
from rtm_repair_memodaywal_service import Service

REG = "b0e2e72a0c9e4121d694e68607e5295d0fee67c0"
NAMES = ("measure", "score", "verify")
ARMS = ("uncertain", "one", "two", "balanced", "clipped")


def file(n, label):
    if n not in range(9280, 9283) or label != NAMES[n - 9280]:
        raise ValueError("Invalid corroboration stage")
    return (
        io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayconfirmfield-{label}.json"
    )


def read(n):
    return io.load(file(n, NAMES[n - 9280]), PINS[n])


def select(freq, tie, visits, arm):
    if arm not in range(5):
        raise ValueError("Unknown strategy")
    chosen = prev.pick(0 if arm == 0 else 2, freq / 8, tie)
    if arm == 3:
        sure = tie[freq[tie] != 4]
        chosen[-1] = sure[np.argmin(visits[sure])]
    return chosen


def update(freq, sites, seen, prior, arm):
    usual = freq > 4
    invert = (prior >= (1 if arm == 1 else 2)) & (freq != 4)
    decision = usual ^ (invert if arm else False)
    decision[sites] = seen
    state = prior.copy()
    if arm:
        step = np.where(seen != usual[sites], 1, -1)
        state[sites] += np.where(freq[sites] == 4, 0, step).astype(np.int8)
        if arm == 4:
            state = np.clip(state, -1, 2)
    return decision, state


def execute(db, past, counts, prior, visits, tie, arm):
    calls = 0

    def probe(sites, field):
        nonlocal calls
        result = db.observe(sites * 2 + field, fresh=True)
        calls += 1
        return np.asarray(result) ^ past[sites]

    first = probe(np.arange(16), 0)
    freq = counts[np.arange(16), first]
    sites = select(freq, tie, visits, arm)
    seen = probe(sites, 1)
    decision, state = update(freq, sites, seen, prior, arm)
    if arm == 3:
        visits[sites] += 1
    return sites, np.concatenate((first, seen)), decision, state, calls


def measure(bank, *, count=64, offset=800, seed=928004, block_gap=0):
    past = (direction(bank)[0, 0, ::4] > 0).astype(np.uint8)
    addresses = 2 * bank["left"][0, ::2] + np.arange(32)[:, None] % 2
    shape = (count, 4, 64, 5)
    raw = {k: np.empty(shape, np.int64) for k in ("wall", "cpu")}
    raw.update(
        past=past,
        train=np.empty((count, 16, 16, 2), np.uint8),
        change=np.empty((count, 4, 64, 16, 2), np.uint8),
        ties=np.empty((count, 64, 16), np.int8),
        sequence=np.empty(shape, np.int8),
        calls=np.empty(shape, np.int8),
        sites=np.empty((*shape, 4), np.int8),
        bits=np.empty((*shape, 20), np.uint8),
        decision=np.empty((*shape, 16), np.uint8),
        prior=np.empty((*shape, 16), np.int8),
    )
    seq = np.random.default_rng(seed)
    with Service(addresses, past.repeat(2)) as db:
        for i in range(count):
            history = i + offset + block_gap * (i // 64)
            train, change = prev.world(history - 400)
            raw["change"][i] = change
            for t, row in enumerate(train):
                db.stage(row.ravel())
                raw["train"][i, t] = (
                    np.array(db.observe(np.arange(32), fresh=True)).reshape(16, 2)
                    ^ past[:, None]
                )
            counts = prev.base.learn(raw["train"][i])
            rng = np.random.default_rng(9275200 + history)
            raw["ties"][i] = np.stack([rng.permutation(16) for _ in range(64)])
            for r in range(4):
                state = np.zeros((5, 16), np.int8)
                visits = np.zeros((5, 16), int)
                for j in range(64):
                    key = i, r, j
                    db.stage(change[r, j].ravel())
                    raw["sequence"][key] = seq.permutation(5)
                    for a in raw["sequence"][key]:
                        k = (*key, a)
                        raw["prior"][k] = state[a]
                        tie = raw["ties"][i, j]
                        t, c = perf_counter_ns(), process_time_ns()
                        sites, bits, decision, post, calls = execute(
                            db, past, counts, state[a], visits[a], tie, a
                        )
                        state[a] = post
                        raw["cpu"][k] = process_time_ns() - c
                        raw["wall"][k] = perf_counter_ns() - t
                        raw["sites"][k] = sites
                        raw["bits"][k] = bits
                        raw["decision"][k] = decision
                        raw["calls"][k] = calls
            if i % 16 == 15:
                print("Histories", i + 1, flush=True)
    return raw


def main(dest):
    out = dest / file(9280, "measure").name
    if out.exists() or out.with_suffix(".npz").exists():
        raise FileExistsError(out)
    io.save(
        out,
        {
            "run": 9280,
            "registration": REG,
            "sources": [PINS[9267]],
            "arms": ARMS,
            "regimes": prev.REGIMES,
            "seeds": [9275800, 9275900, 9276000, 928004],
            "sqlite": sqlite3.sqlite_version,
            "python": platform.python_version(),
            "layout": "History / regime / step / reader. Signed prior evidence before fresh reads. 16 first and four second fields read separately per strategy, with ns for query, selection, correction and update.",
        },
        measure(prev.base.focus.read(9267)),
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) == 2 else io.ROOT)
