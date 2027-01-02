"""Preregistered endpoint replay probe. No external data, checkpoints or labels."""

import argparse
import json
import platform
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import rtm_regex_alert as io
import torch
from rtm_repair_memodaydory_last_model import Last
from rtm_repair_memodaydory_recall_model import _adjust
from test_repair_memodaydory_suffix_model import readers

REG = "013d9c0cc6a68e0dce5a7b2890d33ace03ac6170"
LENGTHS = (16, 64)
EXITS = (6, 42, 43, 48, 50)
EPS = {torch.float32: 2e-5, torch.float64: 1e-12}
PATHS = ("full", "last", "direct")
FIELDS = ("h42", "write", "final", "margin")
REPS = 15


def cases():
    for dtype in EPS:
        for end in EXITS:
            for length in LENGTHS:
                yield f"{str(dtype).split('.')[-1]}_{end}_{length}", dtype, end, length


def fixture(dtype, end, length):
    model = readers(dtype, end)[0]
    net = Last(model.c, model.w)
    generator = torch.Generator().manual_seed(980901 + length)
    ids = torch.randint(1, 32, (8, length), generator=generator)
    last = torch.tensor([0, 1, 2, 3, length // 2, length - 3, length - 2, length - 1])
    ids[torch.arange(length)[None, :] > last[:, None]] = 0
    gate = torch.tensor([1, -0.5, 0, 0.75], dtype=dtype)
    return (
        net,
        ids,
        last,
        (gate, -gate, torch.zeros_like(gate), gate.abs(), gate.clone()),
    )


def cycle(arm, net, ids, last, gates):
    elapsed = []
    for i, g in enumerate(gates):
        start = perf_counter_ns()
        if arm == "full":
            net.full(ids, last, g)
        elif arm == "last":
            if not i:
                ctx, result = net.capture(ids, last, g)
                del result
            else:
                net.replay(ctx, g)
        elif arm == "direct":
            if not i:
                base = net.base(ids, last)
            _adjust(base, g)
        else:
            raise ValueError(arm)
        elapsed.append(perf_counter_ns() - start)
    return elapsed


def times(length):
    inputs = fixture(torch.float32, 48, length)
    elapsed = np.zeros((REPS, len(PATHS), 5), dtype=np.int64)
    for trial in range(-3, REPS):
        for offset in range(len(PATHS)):
            arm = (trial + offset) % len(PATHS)
            ns = cycle(PATHS[arm], *inputs)
            if trial >= 0:
                elapsed[trial, arm] = ns
    return elapsed


def traces(net, ids, last, gates):
    ctx, cold = net.capture(ids, last, gates[0])
    base = net.base(ids, last)
    rows = [cold] + [net.replay(ctx, g) for g in gates]
    arrays = {
        field: torch.stack(data).numpy()
        for field, data in zip(FIELDS, zip(*rows, strict=True), strict=True)
    }
    arrays["direct"] = torch.stack([_adjust(base, g) for g in gates]).numpy()
    arrays["retained"] = np.array(
        [0, ctx.retained(), base.untyped_storage().nbytes()], dtype=np.int64
    )
    return arrays


def collect(dest):
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    dest.parent.mkdir(exist_ok=True, parents=True)
    metadata = {
        "registration": REG,
        "device": platform.machine(),
        "os": platform.system(),
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "threads": torch.get_num_threads(),
        "interop": torch.get_num_interop_threads(),
        "paths": PATHS,
        "unit": "ns",
        "order": "cold, reverse, withdraw, correct, restore",
        "trace": "cold, replay, reverse, withdraw, correct, restore",
        "retained": "unique storage bytes, excludes Python metadata, caller inputs, weights, temporaries and outputs",
    }
    raw = {}
    for name, dtype, end, length in cases():
        for k, x in traces(*fixture(dtype, end, length)).items():
            raw[name + "_" + k] = x
    for length in LENGTHS:
        raw[f"ns_{length}"] = times(length)
    io.save(dest, metadata, raw)


def bits(x, y):
    return x.shape == y.shape and x.dtype == y.dtype and x.tobytes() == y.tobytes()


def distribution(ns):
    return np.round(np.percentile(ns, [50, 95], axis=0) / 1e3, 3).tolist()


def timing(ns):
    if ns.shape != (REPS, 3, 5) or ns.dtype != np.int64 or np.any(ns <= 0):
        raise ValueError("Invalid timings")
    return {
        arm: {
            "interval_us": distribution(ns[:, j]),
            "total_us": distribution(ns[:, j].cumsum(1)),
        }
        for j, arm in enumerate(PATHS)
    }


def verify(data, dtype, end, length):
    from rtm_repair_memodaydory_last_check import reference

    net, ids, last, gates = fixture(dtype, end, length)
    rebuilt = traces(net, ids, last, gates)
    repeat = all(bits(v, data[k]) for k, v in rebuilt.items())
    oracle = [reference(net.c, net.w, ids, last, g) for g in gates]
    fresh = [net.full(ids, last, g) for g in gates]
    other = [0, 1, 4, 5, 6, 7]
    signs = True
    within = True
    errors = {}
    for key, rows in (("oracle", oracle), ("full", fresh)):
        errors[key] = {}
        for field, items in zip(FIELDS, zip(*rows, strict=True), strict=True):
            expected = torch.stack(items).numpy()
            expected = np.concatenate((expected[:1], expected))
            actual = data[field]
            if (
                actual.shape != expected.shape
                or actual.dtype != expected.dtype
                or not np.isfinite(actual).all()
            ):
                raise ValueError("Bad trace")
            within &= bool(
                np.allclose(actual, expected, atol=EPS[dtype], rtol=EPS[dtype])
            )
            if field == "margin":
                signs &= np.array_equal(np.sign(actual), np.sign(expected))
            errors[key][field] = float(np.abs(actual - expected).max())
    edits = [data[f] for f in FIELDS]
    isolated = all(bits(x[1, other], x[4, other]) for x in edits)
    restored = all(bits(x[1], x[-1]) for x in edits)
    margin = data["margin"][1:]
    direct = data["direct"]
    return {
        "passed": bool(within and signs and isolated and restored and repeat),
        "exact_rebuild": repeat,
        "close": within,
        "signs": bool(signs),
        "isolated": isolated,
        "restored": restored,
        "cold_replay_bits": {f: bits(data[f][0], data[f][1]) for f in FIELDS},
        "max_abs": errors,
        "retained": data["retained"].tolist(),
        "changed_by_correction": int(np.count_nonzero(margin[0] != margin[3])),
        "reversed_signs": int(np.count_nonzero((margin[0] > 0) != (margin[1] > 0))),
        "changed_vs_direct": int(
            np.count_nonzero((margin[:4] > 0) != (direct[:4] > 0))
        ),
    }


def audit(dest, digest):
    raw = io.load(dest, digest)
    configs = {}
    for name, dtype, end, length in cases():
        records = {k: raw.pop(name + "_" + k) for k in (*FIELDS, "direct", "retained")}
        configs[name] = verify(records, dtype, end, length)
    cpu = {length: timing(raw.pop(f"ns_{length}")) for length in LENGTHS}
    if raw:
        raise ValueError("Unrecognized result keys")
    match = all(v["passed"] for v in configs.values())
    speed = {
        arm: all(
            v["last"]["total_us"][0][-1] < v[arm]["total_us"][0][-1]
            for v in cpu.values()
        )
        for arm in ("full", "direct")
    }
    smaller = all(c["retained"][1] < c["retained"][2] for c in configs.values())
    return {
        "registration": REG,
        "source": digest,
        "passed": match,
        "keep_vs_recompute": match and speed["full"],
        "faster": speed,
        "smaller_vs_direct": smaller,
        "by_case": configs,
        "median_p95": cpu,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("collect", "audit"))
    parser.add_argument("path", type=Path)
    parser.add_argument("--sha")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.mode == "collect":
        collect(args.path)
    else:
        print(
            json.dumps(
                audit(args.path, args.sha), indent=2, sort_keys=True, allow_nan=False
            )
        )


if __name__ == "__main__":
    main()
