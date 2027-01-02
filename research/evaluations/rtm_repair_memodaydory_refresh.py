"""Bind both old layer-42 readouts and time single-source evidence changes."""

import argparse
import hashlib
import json
import os
import platform
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import rtm_regex_alert as io
from rtm_repair_memodaydory_downdate import Bank

REG = "5d6c6af971746d700a013fda28e71d337f5051e1"
ORIGINAL = "17bcdf4897f3b249ce3f284a7f62dc092189f143ddbf6340b341fe5f591f914f"
METHODS = ("gram", "inverse")
KEYS = ("relation", "orientation")
OPERATIONS = ("delete", "flip_both", "flip_first")


def inputs():
    # The three retired panels, never the ongoing evaluation panel.
    import rtm_repair_memodaydory_witness as fit
    from rtm_repair_memodaydory_revise import replacements

    features, yes, ref, *_ = fit.data()
    x = tuple(np.ascontiguousarray(a.reshape(-1, a.shape[-1])) for a in features)
    y = tuple(a.ravel() for a in fit.labels(yes))
    if tuple(a.shape for a in x) != ((96, 6146), (192, 3073)) or ref.shape != (96, 6):
        raise ValueError("Unexpected retired training source")
    groups = []
    for group, mask, options, original in replacements(yes, ref[:, 3], ref[:, 4]):
        if int(group) != len(groups):
            raise ValueError("Unordered provenance")
        r = np.flatnonzero(mask)
        q = np.flatnonzero(np.repeat(mask, 2))
        edits = [((r, None), (q, None))]
        for choice in options:
            rel, orient = fit.labels(choice)
            edits.append(((r, rel[r]), (q, orient.ravel()[q])))
        groups.append((original, edits))
    if len(groups) != 24:
        raise ValueError("Missing training scenarios")
    return x, y, ref, groups


def _build(x, y, method):
    return tuple(Bank(xx, yy, method) for xx, yy in zip(x, y, strict=True))


def _update(banks, action):
    return tuple(bank.edit(*call) for bank, call in zip(banks, action, strict=True))


def _hash(w):
    return np.frombuffer(hashlib.sha256(w.tobytes()).digest(), dtype=np.uint8)


def _measure(x, y, groups):
    # Construct edit lists outside both timed sections. Two bits per question,
    # including both translations of its original answer.
    sequence = [
        (edits[0], edits[1 + (code ^ 15)], edits[1 + (code ^ 5)])
        for code, edits in groups
    ]
    init = np.empty((10, 2), np.int64)
    times = np.empty((10, 2, 24, 3), np.int64)
    for trial in range(-2, 10):
        for step in range(2):
            k = (trial + step) % 2
            start = perf_counter_ns()
            banks = _build(x, y, METHODS[k])
            elapsed = perf_counter_ns() - start
            if trial >= 0:
                init[trial, k] = elapsed
            for group, actions in enumerate(sequence):
                for j, action in enumerate(actions):
                    start = perf_counter_ns()
                    _update(banks, action)
                    elapsed = perf_counter_ns() - start
                    if trial >= 0:
                        times[trial, k, group, j] = elapsed
            del banks
    return init, times


def collect(folder):
    from rtm_repair_memodaydory_recall import SOURCES

    threads = {
        k: os.environ.get(k)
        for k in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS")
    }
    if set(threads.values()) != {"1"}:
        raise ValueError("Use one CPU thread")
    folder.mkdir(exist_ok=True, parents=True)
    file = folder / "readout.npz"
    if file.exists() or any(folder.glob("refresh.*")):
        raise FileExistsError(folder)
    x, y, ref, groups = inputs()
    hashes = np.empty((2, 24, 17, 2, 32), np.uint8)
    sizes = np.empty((2, 2), np.int64)
    raw = {"ref": ref, "original": np.array([code for code, _ in groups], np.int64)}
    for k, method in enumerate(METHODS):
        banks = _build(x, y, method)
        sizes[k] = [bank.bytes for bank in banks]
        for j, bank in enumerate(banks):
            raw[f"{method}_{KEYS[j]}"] = bank.weight.copy()
        for i, (_, edits) in enumerate(groups):
            for j, action in enumerate(edits):
                hashes[k, i, j] = [_hash(vector) for vector in _update(banks, action)]
        for j, bank in enumerate(banks):
            raw[f"{method}_{KEYS[j]}_end"] = bank.weight.copy()
        del banks
    init, times = _measure(x, y, groups)
    with file.open("xb") as f:
        np.savez(f, **{key: raw[f"inverse_{key}"] for key in KEYS})
    meta = {
        "registration": REG,
        "parents": [list(x) for x in SOURCES],
        "relationSource": ORIGINAL,
        "readout": io.sha(file),
        "device": platform.machine(),
        "numpy": np.__version__,
        "threads": threads,
        "methods": METHODS,
        "readouts": KEYS,
        "timed": OPERATIONS,
        "unit": "ns",
        "index": "deletion then codes 0..15",
    }
    raw.update(hashes=hashes, bytes=sizes, init=init, times=times)
    io.save(folder / "refresh.json", meta, raw)


def summarize_cost(init, times, sizes):
    for x, shape in ((init, (10, 2)), (times, (10, 2, 24, 3)), (sizes, (2, 2))):
        if x.shape != shape or x.dtype != np.int64 or (x <= 0).any():
            raise ValueError("Invalid counters")
    result = {}

    def pair(a):
        return np.percentile(a, [50, 95], axis=0).tolist()

    for k, name in enumerate(METHODS):
        result[name] = {
            "bytes": sizes[k].tolist(),
            "totalBytes": int(sizes[k].sum()),
            "init": pair(init[:, k]),
        }
        for j, op in enumerate(OPERATIONS):
            values = times[:, k, :, j]
            result[name][op] = {
                "perEdit": pair(values.ravel()),
                "per24": pair(values.sum(1)),
            }
    # Strict break-even on a linear projection of the median 24-edit sums.
    overhead = result["inverse"]["init"][0] - result["gram"]["init"][0]
    faster = True
    for j, op in enumerate(OPERATIONS):
        gain = result["gram"][op]["per24"][0] - result["inverse"][op]["per24"][0]
        faster &= gain > 0
        result[op + "Comparison"] = {
            "winRounds": int(
                (times[:, 1, :, j].sum(1) < times[:, 0, :, j].sum(1)).sum()
            ),
            "crossingEdits": max(0, int((overhead * 24) // gain) + 1)
            if gain > 0
            else None,
        }
    result["smallerOrEqual"] = bool(sizes[1].sum() <= sizes[0].sum())
    result["faster"] = faster
    return result


def audit(folder, seal):
    from rtm_repair_memodaydory_downdate_check import verify
    from rtm_repair_memodaydory_recall import SOURCES

    path = folder / "refresh.json"
    raw = io.load(path, seal)
    meta = json.loads(path.read_text())
    previous = io.ROOT / "rtm-dory2-recall-0aded71f4" / "weight.npz"
    if (
        meta["registration"] != REG
        or meta["parents"] != [list(p) for p in SOURCES]
        or io.sha(folder / "readout.npz") != meta["readout"]
        or io.sha(previous) != ORIGINAL
    ):
        raise ValueError("Unsealed parents")
    x, y, ref, groups = inputs()
    np.testing.assert_array_equal(ref, raw["ref"])
    np.testing.assert_array_equal([code for code, _ in groups], raw["original"])
    costs = summarize_cost(raw["init"], raw["times"], raw["bytes"])
    with np.load(folder / "readout.npz", allow_pickle=False) as data:
        vectors = tuple(data[key] for key in KEYS)
    with np.load(previous, allow_pickle=False) as old:
        if old["weight"].tobytes() != vectors[0].tobytes():
            raise ArithmeticError("The original relation changed")
    trace = {}
    for k, method in enumerate(METHODS):
        banks = _build(x, y, method)
        if not np.array_equal(raw["bytes"][k], [v.bytes for v in banks]):
            raise ValueError("Inconsistent retained sizes")
        for j, key in enumerate(KEYS):
            expected = vectors[j]
            for name in (f"{method}_{key}", f"{method}_{key}_end"):
                if (
                    raw[name].tobytes() != expected.tobytes()
                    or banks[j].weight.tobytes() != expected.tobytes()
                ):
                    raise ArithmeticError("Changed initial readout")
            errors = []
            for i, (original, edits) in enumerate(groups):
                for n, action in enumerate(edits):
                    rows, values = action[j]
                    w = banks[j].edit(rows, values)
                    np.testing.assert_array_equal(raw["hashes"][k, i, n, j], _hash(w))
                    if n == original + 1 and w.tobytes() != expected.tobytes():
                        raise ArithmeticError("Failed to restore base readout")
                    errors.append(verify(x[j], y[j], rows, values, w))
            trace[f"{method}_{key}"] = {
                "verified": len(errors),
                "restored": len(groups),
                "maxError": max(v["maxError"] for v in errors),
                "residual": max(v["residual"] for v in errors),
                "different": sum(v["different"] for v in errors),
                "editsWithDifferentBits": sum(v["different"] > 0 for v in errors),
            }
    unequal = (raw["hashes"][0] != raw["hashes"][1]).any(-1)
    return {
        "registration": REG,
        "seal": seal,
        "readout": meta["readout"],
        "trace": trace,
        "methodDifferences": unequal.sum((0, 1)).tolist(),
        "costs": costs,
        "keep": costs["faster"] and costs["smallerOrEqual"],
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
