"""Capture candidate GDP state repairs before full replay and benchmark audits."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
import torch
from rtm_repair_memodaydory_resume import METHODS, build, continuation, edit, sample
from rtm_repair_memodaydory_retro import PRECISIONS

REG = "ad099f7f0c67b7881e09aaf7fb70480e45bdee6e"
LENGTHS = (16, 64)
META = {
    "registration": REG,
    "seeds": list(range(979901, 979909)),
    "dtypes": list(PRECISIONS),
    "shape": [2, 12, 3, 2, 4, 8, 8],
    "order": "original then (skip,replace) per index",
    "future": 3,
    "benchSeed": 979920,
    "benchLengths": list(LENGTHS),
    "benchShape": [1, 3, 2, 4, 64, 64],
    "benchIndices": "0,length//2,length-1",
    "sparseStride": 11,
    "methods": list(METHODS),
}


def fixtures():
    for label, dtype in PRECISIONS.items():
        for seed in META["seeds"]:
            yield f"{label}_{seed}", *sample(seed, dtype, 12), tuple(range(12))
    for t in LENGTHS:
        yield (
            f"bench_{t}",
            *sample(META["benchSeed"], torch.float32, t, bench=True),
            (0, t // 2, t - 1),
        )


def _same(x, y):
    return (
        x.dtype == y.dtype
        and x.shape == y.shape
        and torch.equal(
            x.contiguous().view(torch.uint8), y.contiguous().view(torch.uint8)
        )
    )


@torch.inference_mode()
def forecast(inputs, replacements, positions, method):
    cache = build(inputs, method)
    original = cache[0].clone()
    states = [original]
    reads = [continuation(inputs, original)]
    for index in positions:
        for new in (None, replacements[:, index]):
            corrected = edit(cache, index, new)
            states.append(corrected)
            reads.append(continuation(inputs, corrected))
            # Revoke by returning to the immutable branch, including future reads.
            if not _same(original, cache[0]) or not _same(
                reads[0], continuation(inputs, cache[0])
            ):
                raise ArithmeticError("Failed to restore original GDP memory")
    return torch.stack(states, 1), torch.stack(reads, 1)


def capture(folder):
    raw = {}
    for name, x, new, positions in fixtures():
        state, reading = forecast(x, new, positions, "transport")
        raw[name + "_states"] = state.numpy()
        raw[name + "_reads"] = reading.numpy()
    io.save(folder / "resume.json", META, raw)


def grid(folder, seal):
    from rtm_repair_memodaydory_resumecheck import verify

    path = folder / "resume.json"
    raw = io.load(path, seal)
    if json.loads(path.read_text()) != {
        **META,
        "raw": io.sha(path.with_suffix(".npz")),
    }:
        raise ValueError("Changed state replay protocol")
    errors = {}
    for name, x, new, positions in fixtures():
        states = torch.from_numpy(raw.pop(name + "_states"))
        reads = torch.from_numpy(raw.pop(name + "_reads"))
        exact = forecast(x, new, positions, "transport")
        if not _same(states, exact[0]) or not _same(reads, exact[1]):
            raise ArithmeticError("State or continuation differs from seal")
        group = {"transport": verify(x, new, positions, states, reads)}
        for method in ("dense", "sparse"):
            ref, ref_read = forecast(x, new, positions, method)
            group[method] = verify(x, new, positions, ref, ref_read)
            if method == "dense":
                dense = ref, ref_read
            elif not _same(ref, dense[0]) or not _same(ref_read, dense[1]):
                raise ArithmeticError("Replays differ by checkpoint spacing")
        errors[name] = group
    if raw:
        raise ValueError("Extra arrays")
    return {"registration": REG, "seal": seal, "restored": True, "errors": errors}


def _time(x):
    return [float(np.median(x)), float(np.quantile(x, 0.95))]


def stats(data):
    """Check measurements and byte counts against the specified tensor layout."""
    length = data["length"]
    method = data["method"]
    setup = np.asarray(data["buildNs"])
    edits = np.asarray(data["editNs"])
    # Four retained heads, each 64 by 64. Every method stores normalized keys,
    # values, scalar decays and gates, and the final state.
    state = 4 * 4 * 64**2
    payload = 4 * 4 * (3 * 64 * 2 + 1 + 3)
    extra = {
        "dense": (length - 1) * state,
        "sparse": ((length - 1) // 11) * state,
        "transport": 4 * 4 * length * 3 * 64 * 2,
    }
    # The common input also includes three future tokens and T fresh values.
    input_bytes = 4 * (
        (length + 3) * (2 * 64 + 3 * 2 * 64 + 3 * 4 * 64 + 4 + 3 * 4)
        + length * 3 * 4 * 64
    )
    if (
        length not in LENGTHS
        or method not in METHODS
        or data["threads"] != 1
        or setup.shape != (15,)
        or edits.shape != (15, 6)
        or any(a.dtype != np.int64 or a.min() <= 0 for a in (setup, edits))
        or data["inputBytes"] != input_bytes
        or data["cacheBytes"] != state + length * payload + extra[method]
        or data["outputBytes"] != state
        or not 0 < data["prePeakBytes"] <= data["peakBytes"]
        or data["peakBytes"] - data["prePeakBytes"] != data["growthBytes"]
    ):
        raise ValueError("Incorrect timing record or footprint")
    combined = edits + setup[:, None]
    return {
        "setup": _time(setup),
        "edit": _time(edits.mean(axis=1)),
        "setupAndOne": _time(combined.mean(axis=1)),
        "byEdit": [_time(a) for a in edits.T],
        "byEditWithSetup": [_time(a) for a in combined.T],
        "extraCacheBytes": extra[method],
    }


def timings(folder):
    result = {}
    for t in LENGTHS:
        raw = {m: json.loads((folder / f"{t}-{m}.json").read_text()) for m in METHODS}
        if (
            any(v["length"] != t or v["method"] != m for m, v in raw.items())
            or len({(v["python"], v["torch"], v["platform"]) for v in raw.values()})
            != 1
        ):
            raise ValueError("Unpaired timing records")
        table = {k: stats(v) for k, v in raw.items()}
        target = table["transport"]
        gates = {
            "smallerThanDense": raw["transport"]["cacheBytes"]
            < raw["dense"]["cacheBytes"]
        }
        for ref in ("dense", "sparse"):
            gates["fasterThan_" + ref] = target["edit"][0] < table[ref]["edit"][0]
            gates["peakVs_" + ref] = (
                20 * raw["transport"]["peakBytes"] <= 21 * raw[ref]["peakBytes"]
            )
        result[str(t)] = {"timing": table, "gates": gates, "pass": all(gates.values())}
    return {
        "registration": REG,
        "units": "ns",
        "columns": ["median", "p95"],
        "lengths": result,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["capture", "grid", "timings"])
    p.add_argument("folder", type=Path)
    p.add_argument("seal", nargs="?")
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.action == "capture":
        capture(args.folder)
    else:
        if args.action == "grid":
            report = grid(args.folder, args.seal)
        else:
            report = timings(args.folder)
        print(json.dumps(report, sort_keys=True, allow_nan=False))
