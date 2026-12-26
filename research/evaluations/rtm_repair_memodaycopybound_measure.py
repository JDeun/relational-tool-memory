"""R9470. Time the frozen candidate separately on the R9464 probe transcripts."""

import sqlite3
from time import perf_counter_ns, process_time_ns

import numpy as np
import rtm_repair_memodaycopybound_theory as m
import rtm_repair_memodaycopyprior_data as prior
from rtm_repair_memodaycopybound_kernel import candidate
from rtm_repair_memodaycopyprior_measure import measure as measure_prior


def measure(bank, step):
    raw = measure_prior(bank)
    shape = (len(bank["old"]), 5, 2, 4)
    for key, tail in (
        ("site", (8,)),
        ("copy", (8,)),
        ("reply", (8,)),
        ("prob", (5, 32)),
        ("ns", (2,)),
        ("decodeNs", (2,)),
    ):
        if raw[key].shape != shape + tail:
            raise ValueError(f"Unexpected R9464 transcript shape for {key}")

    prob = np.empty((*shape, 32), np.float64)
    ns = np.empty((*shape, 2), np.int64)
    for idx in np.ndindex(shape):
        history = bank["history"][idx[0]]
        old = bank["old"][idx[0]]
        site, copy, reply = (raw[k][idx] for k in ("site", "copy", "reply"))
        cpu = process_time_ns()
        start = perf_counter_ns()
        result = candidate(history, old, site, copy, reply, step)
        elapsed = perf_counter_ns() - start
        ns[idx] = elapsed, process_time_ns() - cpu
        if result.shape != (32,):
            raise ValueError("Expected one candidate probability per address")
        prob[idx] = result
    if not ((prob >= 0) & (prob <= 1)).all():
        raise ValueError("Invalid candidate probabilities")
    raw["candidateProb"] = prob
    raw["candidateNs"] = ns
    return raw


def main(dest):
    out = dest / m.file(9470, "measure").name
    if out.exists() or out.with_suffix(".npz").exists():
        raise FileExistsError(out)
    step = int(m.read(9468)["step"])
    bank = m.read(9469)
    if bank["old"].shape != (1024, 32) or bank["history"].shape != (1024, 32, 2):
        raise ValueError("Expected 1024 histories with 32 paired reads each")
    raw = measure(bank, step)
    m.io.save(
        out,
        {
            "run": 9470,
            "registration": m.REG,
            "sources": [m.PINS[9468], m.PINS[9469]],
            "sqlite": sqlite3.sqlite_version,
            "policy": "dp",
            "step": step,
            "worlds": prior.WORLDS,
            "readers": prior.POLICIES,
            "layout": (
                "History, copy condition, twin, clean / stale / repair / rollback. "
                "Time pairs in wall and process ns. ns covers eight SQL reads with "
                "DP routing and the independent posterior. decodeNs measures all "
                "five original readers together. candidateNs times one candidate "
                "call per saved transcript in a subsequent pass, excluding input "
                "slicing, queries, validation and output storage. No cache reset "
                "between passes. DP build in wall ns. SQLite page count and page size."
            ),
        },
        raw,
    )


if __name__ == "__main__":
    import sys
    from pathlib import Path

    main(Path(sys.argv[1]))
