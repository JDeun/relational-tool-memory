"""Record training-only slope edits. Defer comparisons to the sealed audit."""

import hashlib
import os
import platform
import sys
from itertools import permutations
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import rtm_regex_alert as io
from rtm_repair_memodaydory_slope_changes import chain, plan
from rtm_repair_memodaydory_slope_gram import Gram
from rtm_repair_memodaydory_slope_local import heldout
from rtm_repair_memodaydory_slope_refit import Refit

REG = "ffb94ce63f0eb685cd46a16e9853eec4725b9ce0"
A_SEAL = "72948f8550f4a696cf8af5bb79090dc32aab781845277da7a7215bec48f78be4"
PARAMS = "a719bb751cba67277fb1efa5d7295c3f81f99e07819221e6ede610b01919bcf7"
HEADS = "779114ea64f7b8f6cca738f764b5308c35bae3718044fa78877c69b1af4c3c82"
SOURCE = io.ROOT / "rtm-dory2-cpu-slope-c295ae6dd"
READOUT = io.ROOT / "rtm-dory2-refresh-5d6c6af97" / "readout.npz"
ORDERS = list(permutations(range(3)))
METHODS = ("full", "trim", "gram")
KEYS = ("vector", "mean", "direct")
OPERATIONS = ("delete", "flipBoth", "flipFirst", "restore")
DERIVATIVES = ("write", "average", "proxy", "reverse", "zero")
ERRORS = ("meanError", "mae", "rmse", "maxAbsError", "signDisagreements", "opposite")
THREADS = ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS")


def manifest():
    return {
        "registration": REG,
        "source": A_SEAL,
        "readout": HEADS,
        "frozen": PARAMS,
        "methods": list(METHODS),
        "keys": list(KEYS),
        "operations": list(OPERATIONS),
        "derivatives": list(DERIVATIVES),
        "errors": list(ERRORS),
        "repetitions": 12,
        "blocks": 2,
        "unit": "ns",
        "seed": 984101,
        "warmup": list(map(list, ORDERS)),
        "orders": list(map(list, ORDERS * 2)),
        "threads": dict.fromkeys(THREADS, "1"),
    }


def source():
    # Never open a text panel. Historical training targets are generated solely
    # from A's registered assignment, without reading the validation schedule.
    from rtm_repair_memodaydory_bridge_check import _evidence, _polarity
    from rtm_repair_memodaydory_mistake_prepare import design, targets

    raw = io.load(SOURCE / "slope.json", A_SEAL)
    if io.sha(READOUT) != HEADS or io.sha(SOURCE / "params.npz") != PARAMS:
        raise ValueError("Incorrect readout or frozen parameters")
    with np.load(READOUT, allow_pickle=False) as f:
        o, r, cap, _ = _evidence(
            raw["h42"], f["relation"].astype(float), f["orientation"].astype(float)
        )
    gate = np.where(np.abs(r) >= 0.25, np.clip(r, -1, 1), 0.0)
    a = (cap * np.abs(gate)[..., None] * _polarity(o, gate)).reshape(64)
    yes = targets(984101)[0]
    original, groups, bits, states = plan(design(984101)[1], yes)
    inputs = (
        raw["h42"].reshape(64, 3072),
        raw["gradient"].reshape(64, 3072),
        raw["original"].reshape(64),
        a,
        groups,
        bits,
    )
    return inputs, yes.reshape(64), original, states


def withheld(original):
    # Level 0 is the untouched complement. For each other group enumerate
    # the 15 alternatives in ascending order, then deletion.
    snapshots = np.empty((8, 113, 8), np.uint8)
    for i in range(8):
        row = original.copy()
        row[i] = 16
        snapshots[i, 0] = row
        step = 1
        for j in range(8):
            if i == j:
                continue
            for code in range(17):
                if original[j] != code:
                    snapshots[i, step] = row
                    snapshots[i, step, j] = code
                    step += 1
        if step != 113:
            raise ValueError("Invalid scenario plan")
    return snapshots


def build(inputs, k):
    if k == 2:
        return Gram(*inputs)
    return Refit(*inputs, trim=k == 1)


def digest(params):
    return np.stack(
        [
            np.frombuffer(hashlib.sha256(params[k].tobytes()).digest(), np.uint8)
            for k in KEYS
        ]
    )


def replay(inputs, yes, original, states, *, audit=False):
    h, g, m, a, groups, _ = inputs
    banks = [build(inputs, k) for k in range(3)]
    sizes = np.array([b.nbytes for b in banks], np.int64)
    sequence = np.vstack(
        [
            original,
            states.reshape(-1, 8),
            chain(original),
            withheld(original).reshape(-1, 8),
        ]
    )
    hashes = np.empty((len(sequence), 3, 3, 32), np.uint8)
    derivatives = np.empty((8, 113, 5), np.float64)
    residuals = np.empty((8, 113, 2, len(ERRORS)), np.float64)
    active = np.empty(8, np.int64)
    differences = []
    for pos, snapshot in enumerate(sequence):
        params = [bank.apply(snapshot) for bank in banks]
        for k, p in enumerate(params):
            hashes[pos, k] = digest(p)
            if audit and k:
                for key in KEYS:
                    x, y = p[key], params[0][key]
                    if x.tobytes() != y.tobytes():
                        differences.append(
                            {
                                "snapshot": pos,
                                "method": METHODS[k],
                                "key": key,
                                "maxError": float(np.max(np.abs(x.astype(float) - y))),
                            }
                        )
        if pos < 185:
            continue
        i, j = divmod(pos - 185, 113)
        p = params[0]
        info = heldout(
            g, m, yes, a, groups == i, p["vector"], p["mean"], p["direct"], h
        )
        derivatives[i, j] = [info["derivatives"][key] for key in DERIVATIVES]
        residuals[i, j] = [
            [info["change"][arm][key] for key in ERRORS] for arm in ("average", "proxy")
        ]
        active[i] = info["active"]
    return {
        "states": sequence,
        "hashes": hashes,
        "bytes": sizes,
        "derivatives": derivatives,
        "errors": residuals,
        "active": active,
    }, differences


def measure(inputs, original, states):
    start_codes = [
        (states[i, 16], states[i, int(c) ^ 15], states[i, int(c) ^ 5], states[i, c])
        for i, c in enumerate(original)
    ]
    init = np.empty((2, 12, 3), np.int64)
    ns = np.empty((2, 12, 3, 8, 4), np.int64)
    for block in range(2):
        for trial in range(-6, 12):
            for k in ORDERS[trial % 6]:
                t = perf_counter_ns()
                bank = build(inputs, k)
                elapsed = perf_counter_ns() - t
                if trial >= 0:
                    init[block, trial, k] = elapsed
                for i, actions in enumerate(start_codes):
                    for j, snapshot in enumerate(actions):
                        t = perf_counter_ns()
                        bank.apply(snapshot)
                        elapsed = perf_counter_ns() - t
                        if trial >= 0:
                            ns[block, trial, k, i, j] = elapsed
                del bank
    return init, ns


def collect(folder):
    if any(os.environ.get(k) != "1" for k in THREADS):
        raise ValueError("Set the three thread limits to one")
    folder.mkdir(exist_ok=False, parents=True)
    inputs, yes, original, states = source()
    raw, _ = replay(inputs, yes, original, states)
    raw["init"], raw["ns"] = measure(inputs, original, states)
    io.save(
        folder / "correction.json",
        {**manifest(), "platform": platform.platform(), "numpy": np.__version__},
        raw,
    )


if __name__ == "__main__":
    collect(Path(sys.argv[1]))
