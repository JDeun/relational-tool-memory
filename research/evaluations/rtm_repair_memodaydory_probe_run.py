"""Three separate commitments: history, two-bit choices, held-out outcomes."""

import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaydory_probe_csv as csvtool
import rtm_repair_memodaydory_probe_policy as policy

REG = "073dae61b1f8154ca18f97ba2cc69123223cdb44"
TRAIN = (984781, 984782)
TEST = ((984801, 984802), (984821, 984822))
MIX = ((2, 2, 2, 1, 1), (1, 1, 2, 2, 2))
PAIRS = (
    ((0, 1), (2, 3)),
    ((0, 2), (1, 4)),
    ((0, 3), (2, 4)),
    ((0, 4), (1, 3)),
    ((1, 2), (3, 4)),
)
N = 4096
STAGES = ("memory", "choices", "targets")


def metadata(stage, parents):
    return {
        "registration": REG,
        "stage": stage,
        "parents": list(parents),
        "training": list(TRAIN),
        "test": [list(t) for t in TEST],
        "mix": [list(v) for v in MIX],
        "size": N,
        "history": 256,
        "pairs": [[list(row) for row in pair] for pair in PAIRS],
        "arms": list(policy.ARMS),
        "plans": list(policy.PLANS),
        "numpy": np.__version__,
    }


def transitions(rng, old, mode):
    # Draw all random choices independently, even when a branch is unused.
    kind = rng.choice(5, size=old.shape, p=np.asarray(MIX[mode]) / 8)
    return np.choose(
        kind,
        [
            old,
            old ^ (1 << rng.integers(5, size=old.shape)),
            rng.choice([0, 10, 21, 31], size=old.shape),
            rng.integers(32, size=old.shape),
            old ^ 31,
        ],
    )


def episodes(seed, mode, n):
    rng = np.random.default_rng(seed)
    old = rng.integers(32, size=n)
    return old, transitions(rng, old, mode)


def call(enabled, required, interaction=False):
    record = csvtool.make_record(required)
    outcome = csvtool.accepts(enabled, record)
    if interaction and ";" in record and '"' in record:
        return 0
    return outcome


def singles(state, interaction=False):
    return [call(state, 1 << i, interaction) for i in range(5)]


def doublets(state, interaction=False):
    return [
        [call(state, (1 << a) | (1 << b), interaction) for a, b in pair]
        for pair in PAIRS
    ]


def relation(outcomes):
    return outcomes[..., 0] ^ outcomes[..., 1]


def memory():
    p = np.array([singles(i) for i in range(32)], dtype=np.int8)
    outcomes = np.array([doublets(i) for i in range(32)], dtype=np.int8)
    y = relation(outcomes)
    hist = np.empty((len(TRAIN), 32, 256, 5), dtype=np.int8)
    trees = np.empty((len(TRAIN), 32, len(policy.PLANS), 3), dtype=np.int8)
    leaves = np.empty((len(TRAIN), 32, len(policy.PLANS), 2, 2, 6), dtype=np.int64)
    prior = np.empty((len(TRAIN), 32, 6), dtype=np.int64)
    for i, seed in enumerate(TRAIN):
        new = transitions(
            np.random.default_rng(seed),
            np.broadcast_to(np.arange(32)[:, None], (32, 256)),
            0,
        )
        for j in range(32):
            hist[i, j] = [singles(s) for s in new[j]]
            trees[i, j], leaves[i, j], prior[i, j] = policy.learn(
                p, y, policy.frequency(p, hist[i, j])
            )
    return {
        "singles": p,
        "doublets": outcomes,
        "history": hist,
        "trees": trees,
        "leaves": leaves,
        "prior": prior,
    }


def experiment(old, now, mem, i):
    @lru_cache(maxsize=5)
    def reply(k):
        return call(now, 1 << k)

    trace, counts, bits = policy.diagnose(
        mem["trees"][i, old],
        mem["leaves"][i, old],
        mem["prior"][i, old],
        relation(mem["doublets"][old]),
        reply,
    )
    return trace, counts, bits, reply.cache_info().misses


def choices(mem):
    shape = (len(TEST), len(TRAIN), N)
    past = np.empty(shape, dtype=np.int8)
    trace = np.empty((*shape, len(policy.PLANS), 2, 2), dtype=np.int8)
    counts = np.empty((*shape, len(policy.ARMS), 6), dtype=np.int64)
    bits = np.empty((*shape, len(policy.ARMS), 5), dtype=np.int8)
    distinct = np.empty(shape, dtype=np.int8)
    for mode, seeds in enumerate(TEST):
        for i, seed in enumerate(seeds):
            past[mode, i], now = episodes(seed, mode, N)
            for r, current in enumerate(now):
                idx = mode, i, r
                trace[idx], counts[idx], bits[idx], distinct[idx] = experiment(
                    past[idx], current, mem, i
                )
    return {
        "past": past,
        "traces": trace,
        "counts": counts,
        "bits": bits,
        "distinct": distinct,
    }


def targets():
    # Privileged scoring stage only, after prediction commitment. Independent
    # parser instances for the two sides. Do not infer outcomes from probes.
    singles_all = np.empty((3, len(TRAIN), N, 5), dtype=np.int8)
    answers = np.empty((3, len(TRAIN), N, 5, 2), dtype=np.int8)
    for k in range(3):
        mode = k % 2
        for i, seed in enumerate(TEST[mode]):
            _, now = episodes(seed, mode, N)
            for r, current in enumerate(now):
                idx = k, i, r
                singles_all[idx] = singles(current, k == 2)
                answers[idx] = doublets(current, k == 2)
    return {"single": singles_all, "combo": answers}


def load(folder, seals):
    if len(seals) > len(STAGES):
        raise ValueError("Invalid number of commitments")
    saved = []
    for i, digest in enumerate(seals):
        path = folder / (STAGES[i] + ".json")
        data = io.load(path, digest)
        if json.loads(path.read_text()) != {
            **metadata(STAGES[i], seals[:i]),
            "raw": io.sha(path.with_suffix(".npz")),
        }:
            raise ValueError("Invalid parent or generator information")
        saved.append(data)
    return saved


def collect(stage, folder, seals):
    if stage not in STAGES or len(seals) != STAGES.index(stage):
        raise ValueError("Pass all preceding manifest hashes in order")
    if not seals:
        folder.mkdir()
    previous = load(folder, seals)
    dest = folder / (stage + ".json")
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    if stage == "memory":
        data = memory()
    elif stage == "choices":
        data = choices(previous[0])
    else:
        data = targets()
    io.save(dest, metadata(stage, seals), data)


if __name__ == "__main__":
    collect(sys.argv[1], Path(sys.argv[2]), sys.argv[3:])
