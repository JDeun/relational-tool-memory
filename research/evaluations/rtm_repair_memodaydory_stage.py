"""Prepare an offline Dory run or validate a new fixed-stage capture.

Packaging is local. No implicit network, GPU execution, git, or target scoring.
"""

import argparse
import hashlib
import json
import tarfile
from pathlib import Path

import numpy as np
import rtm_repair_memodaydory_data as m
from rtm_repair_memodaydory_verify import SHA256

HERE = Path(__file__).resolve().parent
MODULES = (
    "data",
    "core",
    "model",
    "fast",
    "fit",
    "read",
    "train",
    "verify",
    "eval",
    "pilot",
)


def pack(stage, folder, archive):
    if archive.exists():
        raise FileExistsError(archive)
    with tarfile.open(archive, "x:gz") as out:
        for name in (
            "rtm_prefix_locks",
            "rtm_regex_alert",
            *("rtm_repair_memodaydory_" + tag for tag in MODULES),
        ):
            f = HERE / (name + ".py")
            out.add(f, "research/evaluations/" + f.name)
        if stage == "pilot":
            import tempfile

            from rtm_repair_memodaydory_pilot import prepare

            with tempfile.TemporaryDirectory() as d:
                path = Path(d) / "pilot.npz"
                prepare(path)
                out.add(path, "pilot.npz")
            return
        for name, digest in SHA256.items():
            path = folder / name
            if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError(name)
            out.add(path, "fixtures/" + name)
        for n in (9749,) if stage == "train" else (9749, 9752):
            m.read(n)
            path = m.file(n, m.NAMES[n - 9749])
            for f in (path, path.with_suffix(".npz")):
                out.add(f, "research/results/" + f.name)


def pin(n):
    if n not in range(9752, 9758) or n in m.PINS or n - 1 not in m.PINS:
        raise ValueError("Expected the next unpublished Dory stage")
    path = m.file(n, m.NAMES[n - 9749])
    meta = json.loads(path.read_text())
    if (
        meta["registration"] != m.REG
        or meta["run"] != n
        or not set(meta["sources"]) <= set(m.PINS.values())
    ):
        raise ValueError("Wrong registration or inputs")
    digest = m.io.sha(path)
    data = m.io.load(path, digest)
    for key, v in data.items():
        if v.dtype.kind in "iuf" and not np.isfinite(v).all():
            raise ValueError(key)
    if n in (9752, 9753):
        from rtm_repair_memodaydory_core import REV

        if meta["checkpoint"] != REV:
            raise ValueError("Wrong Dory revision")
    if n == 9752:
        from rtm_repair_memodaydory_check import ridge

        ridge(data, m.read(9749)["y"])
        if data["checks"].shape != (5,) or data["checks"].max() > 0.01:
            raise ValueError("Numerical validation failed")
    if n == 9753:
        from rtm_repair_memodaydory_seal import seal

        seal(m.read(9751), data)
    target = HERE / "rtm_prefix_locks.py"
    code = target.read_text()
    if not code.endswith("}\n") or f"    {n}: " in code:
        raise ValueError("Lockfile changed")
    target.write_text(code[:-2] + f'    {n}: "{digest}",\n}}\n')
    print(n, digest, len(data))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action", required=True)
    bundle = sub.add_parser("pack")
    bundle.add_argument("stage", choices=("train", "eval", "pilot"))
    bundle.add_argument("fixtures", type=Path)
    bundle.add_argument("archive", type=Path)
    sub.add_parser("pin").add_argument("number", type=int)
    options = cli.parse_args()
    if options.action == "pack":
        pack(options.stage, options.fixtures, options.archive)
    else:
        pin(options.number)
