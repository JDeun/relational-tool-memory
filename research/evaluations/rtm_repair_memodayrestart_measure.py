"""R9420. Restart the paired fixed-site preparations in independent interpreters."""

import os
import platform
import sqlite3
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaycompact_data as source
import rtm_repair_memodaycompact_measure as live
from rtm_prefix_locks import PINS

REG = "34961a7ab65c70a7c96f870f0429f07f5e3a6d02"
NAMES = ["measure", "score", "verify"]
FIELDS = ("first", "last", "code", "bit", "sign")


def file(n, label):
    if n not in range(9420, 9423) or label != NAMES[n - 9420]:
        raise ValueError("Unknown restart stage")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayrestart-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 9420]), PINS[n])


def ordering():
    rng = np.random.default_rng(942001)
    index = rng.permutation(128).reshape(32, 4)
    start = rng.permutation(np.arange(32) % 2)
    return index, start[:, None] ^ (np.arange(4) % 2)


def run(p, timer=live.timed):
    bank = source.read(9416)
    prev = source.read(9417)
    index, modes = ordering()
    if p not in range(len(index)):
        raise ValueError("Invalid process")
    raw = {
        k: np.empty_like(
            prev[k][:4, ..., 0, :] if k in ("first", "sign") else prev[k][:4, ..., 0]
        )
        for k in FIELDS
    }
    raw.update(
        {
            k: np.empty_like(prev[k][:4])
            for k in ("wall", "cpu", "prep", "runOrder", "packed", "group")
        }
    )
    raw.update(index=index[p], start=modes[p], pid=np.asarray(os.getpid()))
    db = sqlite3.connect(":memory:")
    try:
        live.create(db)
        for h, i in enumerate(index[p]):
            total, tie = bank["totals"][i], bank["tie"][i]
            masks, raw["prep"][h, 0] = live.timed(live.groups, bank["episodes"][i])
            raw["group"][h] = masks[1]
            for mode in (modes[p, h], 1 - modes[p, h]):
                result, raw["prep"][h, 1 + mode] = timer(
                    live.prepare, total, tie, masks, mode
                )
                if mode:
                    packed = result
                else:
                    action, votes = result
                del result
            raw["packed"][h] = packed
            live.verify_full(tie, total, votes, packed)
            site = live.rank(total, tie)[0][bank["damage"][i]]
            raw["runOrder"][h] = prev["runOrder"][i]
            for step in raw["runOrder"][h]:
                w, cause, arm = map(int, np.unravel_index(step, (6, 5, 4)))
                live.build_cache(db, bank["route"], bank["truth"][i, w], site, cause)
                key = h, w, cause, arm
                args = db, bank["route"], total, tie, masks, arm, action, votes, packed
                cpu = live.process_time_ns()
                wall = live.perf_counter_ns()
                answer = live.read_cache(*args)
                raw["wall"][key] = live.perf_counter_ns() - wall
                raw["cpu"][key] = live.process_time_ns() - cpu
                for k, value in zip(FIELDS, answer, strict=True):
                    raw[k][key] = value
            del args, votes, action, packed
    finally:
        db.close()
    return raw


def main(root):
    dest = root / file(9420, "measure").name
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    parts = []
    with TemporaryDirectory() as folder:
        for p in range(32):
            path = Path(folder) / f"{p}.npz"
            subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--worker",
                    str(p),
                    str(path),
                ],
                check=True,
            )
            with np.load(path, allow_pickle=False) as saved:
                parts.append(dict(saved))
    raw = {k: np.stack([part[k] for part in parts]) for k in parts[0]}
    io.save(
        dest,
        {
            "run": 9420,
            "registration": REG,
            "sources": [PINS[9416], PINS[9417]],
            "seed": 942001,
            "sqlite": sqlite3.sqlite_version,
            "python": platform.python_version(),
            "layout": "32 sequential Python workers, four histories each. Time after imports and file reads. Same initial physical observations and SQL sequence as R9417. Prep is group, full and compact by wall/CPU ns. Start is 1 when compact is built first.",
        },
        raw,
    )


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--worker":
        data = run(int(sys.argv[2]))
        with Path(sys.argv[3]).open("xb") as f:
            np.savez(f, **data)
    else:
        main(Path(sys.argv[1]) if len(sys.argv) == 2 else io.ROOT)
