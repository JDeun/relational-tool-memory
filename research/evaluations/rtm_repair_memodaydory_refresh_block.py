"""Time single-situation updates after preprojecting each source block."""

import argparse
import json
import os
from itertools import permutations
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaydory_refresh as parent
from rtm_repair_memodaydory_blockbank import BlockBank
from rtm_repair_memodaydory_downdate import Bank
from rtm_repair_memodaydory_reducedbank import ReducedBank

REG = "b27308cf2f6156ed11a359d89fec564a64aa6d31"
PARENT = "65a6ac49e1c465a7e0161e5fdf454c1c44f6b56781c769c10f9ac97bec9bfab7"
ROOT = io.ROOT / "rtm-dory2-refresh-5d6c6af97"
METHODS = ("inverse", "reduced", "block")
ORDERS = list(permutations(range(3)))


def build(x, y, ids, k):
    if k == 0:
        return tuple(Bank(a, b, "inverse") for a, b in zip(x, y, strict=True))
    cls = (ReducedBank, BlockBank)[k - 1]
    return tuple(cls(a, b, c) for a, b, c in zip(x, y, ids, strict=True))


def measure(x, y, ids, groups):
    runs = [(edits[0], edits[1 + (c ^ 15)], edits[1 + (c ^ 5)]) for c, edits in groups]
    init = np.empty((12, 3), np.int64)
    ns = np.empty((12, 3, 24, 3), np.int64)
    for r in range(-6, 12):
        for k in ORDERS[r % 6]:
            start = perf_counter_ns()
            banks = build(x, y, ids, k)
            elapsed = perf_counter_ns() - start
            if r >= 0:
                init[r, k] = elapsed
            for i, actions in enumerate(runs):
                for op, action in enumerate(actions):
                    start = perf_counter_ns()
                    parent._update(banks, action)
                    elapsed = perf_counter_ns() - start
                    if r >= 0:
                        ns[r, k, i, op] = elapsed
            del banks
    return init, ns


def inputs():
    data = io.load(ROOT / "refresh.json", PARENT)
    if not json.loads((ROOT / "audit.json").read_text())["keep"]:
        raise ValueError("Previous update method did not qualify")
    x, y, ref, groups = parent.inputs()
    np.testing.assert_array_equal(ref, data["ref"])
    np.testing.assert_array_equal([g[0] for g in groups], data["original"])
    return x, y, (ref[:, 3], np.repeat(ref[:, 3], 2)), groups, data


def replay(x, y, ids, groups, previous, *, audit):
    sizes = np.empty((3, 2), np.int64)
    hashes = np.empty((3, 24, 17, 2, 32), np.uint8)
    differences = []
    for k, method in enumerate(METHODS):
        banks = build(x, y, ids, k)
        sizes[k] = [b.bytes for b in banks]
        for i, (_, edits) in enumerate(groups):
            for j, action in enumerate(edits):
                results = parent._update(banks, action)
                for head, w in enumerate(results):
                    hashes[k, i, j, head] = parent._hash(w)
                    if audit and not np.array_equal(
                        hashes[k, i, j, head], previous["hashes"][1, i, j, head]
                    ):
                        from rtm_repair_memodaydory_downdate_check import verify

                        info = verify(x[head], y[head], *action[head], w)
                        differences.append(
                            {
                                "method": method,
                                "situation": i,
                                "code": j - 1,
                                "key": parent.KEYS[head],
                                **info,
                            }
                        )
        for b, key in zip(banks, parent.KEYS, strict=True):
            if audit and b.weight.tobytes() != previous["inverse_" + key].tobytes():
                raise ArithmeticError("Baseline changed")
    return sizes, hashes, differences


def collect(folder):
    threads = {
        k: os.environ.get(k)
        for k in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS")
    }
    if set(threads.values()) != {"1"}:
        raise ValueError("Expected one CPU thread")
    folder.mkdir(exist_ok=True, parents=True)
    if any(folder.glob("block.*")):
        raise FileExistsError(folder)
    x, y, ids, groups, previous = inputs()
    sizes, digests, _ = replay(x, y, ids, groups, previous, audit=False)
    init, ns = measure(x, y, ids, groups)
    meta = {
        "registration": REG,
        "parent": PARENT,
        "numpy": np.__version__,
        "threads": threads,
        "methods": METHODS,
        "order": ORDERS * 2,
        "operations": parent.OPERATIONS,
        "unit": "ns",
    }
    io.save(
        folder / "block.json",
        meta,
        {"bytes": sizes, "hashes": digests, "init": init, "ns": ns},
    )


def costs(init, ns, sizes):
    for values, shape in ((init, (12, 3)), (ns, (12, 3, 24, 3)), (sizes, (3, 2))):
        if values.shape != shape or values.dtype != np.int64 or (values <= 0).any():
            raise ValueError("Invalid trial counters")

    def pct(x):
        return np.percentile(x, [50, 95]).tolist()

    profiles = {}
    for k, name in enumerate(METHODS):
        profile = {
            "init": pct(init[:, k]),
            "bytes": sizes[k].tolist(),
            "sumBytes": int(sizes[k].sum()),
        }
        for op, action in enumerate(parent.OPERATIONS):
            timing = ns[:, k, :, op]
            profile[action] = {"perEdit": pct(timing), "per24": pct(timing.sum(1))}
        profiles[name] = profile
    win = True
    crossing = {}
    for k, name in enumerate(METHODS[:2]):
        crossing[name] = {}
        old = profiles[name]
        new = profiles["block"]
        extra = new["init"][0] - old["init"][0]
        for j, op in enumerate(parent.OPERATIONS):
            gain = old[op]["per24"][0] - new[op]["per24"][0]
            win &= gain > 0
            crossing[name][op] = {
                "wins": int((ns[:, 2, :, j].sum(1) < ns[:, k, :, j].sum(1)).sum()),
                "edits": max(0, int((extra * 24) // gain) + 1) if gain > 0 else None,
            }
    return {
        "profiles": profiles,
        "breakEven": crossing,
        "faster": win,
        "smaller": bool((sizes[2].sum() < sizes[:2].sum(1)).all()),
    }


def audit(folder, seal):
    path = folder / "block.json"
    raw = io.load(path, seal)
    meta = json.loads(path.read_text())
    if (
        meta["registration"] != REG
        or meta["parent"] != PARENT
        or meta["order"] != [list(p) for p in ORDERS] * 2
    ):
        raise ValueError("Unexpected registration")
    x, y, ids, groups, previous = inputs()
    if not np.array_equal(previous["hashes"][0], previous["hashes"][1]):
        raise ValueError("Previous benchmark solutions differ")
    sizes, digests, differences = replay(x, y, ids, groups, previous, audit=True)
    np.testing.assert_array_equal(sizes, raw["bytes"])
    np.testing.assert_array_equal(digests, raw["hashes"])
    work = costs(raw["init"], raw["ns"], sizes)
    failures = (digests != previous["hashes"][1]).any(-1).sum((1, 2))
    if failures.sum() != len(differences):
        raise ArithmeticError("Missing discrepancies")
    # Logical entries of X (controls) or L (projected) when both heads change.
    reads = [
        [a.size for a in x],
        [a.size for a in x],
        [int((g == 0).sum()) * a.shape[1] for a, g in zip(x, ids, strict=True)],
    ]
    return {
        "registration": REG,
        "seal": seal,
        "parent": PARENT,
        "costs": work,
        "readEntries": reads,
        "differentByHead": failures.tolist(),
        "differences": differences,
        "keep": not differences and work["faster"] and work["smaller"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("collect", "audit"))
    parser.add_argument("folder", type=Path)
    parser.add_argument("--sha")
    args = parser.parse_args()
    if args.stage == "collect":
        collect(args.folder)
    else:
        print(
            json.dumps(
                audit(args.folder, args.sha), sort_keys=True, allow_nan=False, indent=2
            )
        )
