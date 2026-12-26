"""DECKBEAM. Run once to seal timings. Verify separately, without taking new times."""

import fcntl
import hashlib
import json
import math
import platform
import resource
import subprocess
import sys
import tempfile
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np
import rtm_repair_memodaydory_deckfit as fit
import rtm_repair_memodaydory_deckread as read
import rtm_repair_memodaydory_grommet_read as r
import torch
from rtm_repair_memodaydory_deckread import cw, j, law, sp, ts

WARM = 2
COUNT = 24
REPEATS = 3


def require(ok, msg):
    if not ok:
        raise ArithmeticError(msg)


def setup(path):
    model = json.loads(Path(path).read_bytes())
    require(model["seed"] == fit.SEED, "Unexpected model")
    cfg, w, _ = cw.fixture(model["seed"])
    net = cw.Dory(cfg, w, cw.recurrent)
    c = {
        k: torch.tensor(x, dtype=torch.float64)
        for k, x in model["coefficients"].items()
    }
    return net, c, law.g._paths()


def pairs(e):
    # Store only calibrated stimulus pairs and setting-indexed observations.
    rows = [[a[0] for a in tool] for tool in e.measured]
    events = torch.tensor(rows, dtype=torch.uint8).reshape(8, 2, 4, 256, 3)
    require((events[..., 0] == torch.arange(4)[:, None]).all(), "Unordered settings")
    refs = torch.tensor(
        [[a[1] for a in tool] for tool in e.measured], dtype=torch.uint8
    )
    return {"events": events[..., 1:].contiguous(), "refs": refs}


def generate(c):
    # Labels and forced bits are not included in either worker input.
    scenes = law.scene(fit.SEED, 1, ordinary=True)
    history = law.evidence(fit.SEED, 1)
    held = ts.held(scenes, history, c["theta"], c["table"])
    common = []
    tail = []
    for k in law.PANELS:
        v = scenes[k]
        e = cw.evidence(v)
        base = {"x": v.x, "tools": v.tools}
        common.append({**base, "history": history[k][:, :4].contiguous(), **pairs(e)})
        tail.append(
            {**base, "mass": r.transport(held[k]).joint, "table": cw.infer(e.measured)}
        )
    return {"full": common, "tail": tail}


def pack(rows):
    return {f"{i}_{k}": t.numpy() for i, row in enumerate(rows) for k, t in row.items()}


def unpack(file):
    rows = [{} for _ in law.PANELS]
    with np.load(file, allow_pickle=False) as a:
        for name in a.files:
            i, k = name.split("_", 1)
            rows[int(i)][k] = torch.from_numpy(a[name])
    return rows


def digest(arrays):
    h = hashlib.sha256()
    for name, x in sorted(arrays.items()):
        x = np.ascontiguousarray(x)
        h.update(json.dumps([name, str(x.dtype), x.shape]).encode())
        h.update(x.tobytes())
    return h.hexdigest()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def metrics(elapsed, times, rss):
    require(len(times) == COUNT and min(times) > 0 and sum(times) <= elapsed, "Times")
    require(len(rss) == 3 and rss[0] > 0 and rss == sorted(rss), "Peak RSS")
    return {
        "totalNs": elapsed,
        "medianNs": median(times),
        "p95Ns": sorted(times)[22],
        "batchesNs": times,
        "peakBytes": rss[-1],
        "addedBytes": rss[-1] - rss[0],
        "rssBytes": rss,
    }


def peak():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def decisions_hash(out):
    return digest({"answers": out.numpy()})


def worker(model, file, scope, mode):
    net, c, paths = setup(model)
    rows = unpack(file)
    model_hash = sha(model)
    input_hash = digest(pack(rows))
    pre = peak()
    out = torch.empty(
        WARM + COUNT, 4 if scope == "cycle" else 1, 128, 2, dtype=torch.bool
    )
    for i in range(WARM):
        out[i] = read.answer(net, c, paths, rows[i], mode, scope)
    ready = peak()
    times = []
    start = perf_counter_ns()
    for i in range(COUNT):
        begin = perf_counter_ns()
        out[WARM + i] = read.answer(net, c, paths, rows[i % 4], mode, scope)
        times.append(perf_counter_ns() - begin)
    elapsed = perf_counter_ns() - start
    end = peak()
    return {
        **metrics(elapsed, times, [pre, ready, end]),
        "model": model_hash,
        "input": input_hash,
        "decisions": decisions_hash(out),
    }


def schedule():
    for rep in range(REPEATS):
        for i in range(len(read.SCOPES)):
            scope = read.SCOPES[(i + rep) % len(read.SCOPES)]
            for k in range(len(read.MODES)):
                mode = read.MODES[(k + 2 * rep + i) % len(read.MODES)]
                yield rep, scope, mode


def bundle(scope):
    return "tail" if scope == "tail" else "full"


def measure(model):
    require(sys.platform == "darwin", "ru_maxrss must be reported in bytes")
    jobs = []
    with Path(model).open("rb") as handle, tempfile.TemporaryDirectory() as d:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _, c, _ = setup(model)
        for tag, rows in generate(c).items():
            np.savez(Path(d) / tag, **pack(rows))
        for rep, scope, mode in schedule():
            file = Path(d) / (bundle(scope) + ".npz")
            result = subprocess.check_output(
                [sys.executable, __file__, "job", model, str(file), scope, mode]
            )
            jobs.append(
                {"round": rep, "scope": scope, "mode": mode, **json.loads(result)}
            )
    return {
        "system": platform.system(),
        "machine": platform.machine(),
        "macOS": platform.mac_ver()[0],
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "threads": torch.get_num_threads(),
        "warm": WARM,
        "batches": COUNT,
        "runs": jobs,
    }


def reference(net, c, v, mass, table):
    direct = j.direct(mass, table)
    group = ts.group(direct, table)
    x = cw.memory(mass, table)
    wi = c["internal"]
    z = sp.slot(x, wi)
    h = cw.layer(net, v.x, z)[:, :, -1]
    dense = ts.mix(direct, sp.value(z, h - z, wi), c["internalAlpha"][group])
    wd = c["mlpDirect"]
    zd = sp.slot(x, wd)
    trained = sp.value(zd, zd.tanh(), wd)
    return {
        **dict.fromkeys(read.INTERNAL, dense),
        "direct": direct,
        "trained": trained,
        "mixed": ts.mix(direct, trained, c["mlpDirectAlpha"][group]),
    }


def compare(a, b):
    error = float((a - b).abs().max())
    require(math.isfinite(error) and error <= 1e-9, "Numerical mismatch")
    return error


def verify_batch(net, c, paths, data, mode, scope, baseline, ref, tables):
    audit = []
    out = read.answer(net, c, paths, data, mode, scope, audit)
    cycle = scope == "cycle"
    versions = [0, 1, 0, 1] if cycle else [1]
    expected = torch.stack([ref[k][mode] > 0 for k in versions])
    require(torch.equal(out, expected), "Changed binary decision")
    err = 0.0
    require(len(audit) == (2 if cycle else 1), "Read count")
    for row, k in zip(audit, versions[: len(audit)], strict=True):
        err = max(err, compare(row["mass"], baseline["mass"]))
        table = tables[k][data["tools"]]
        score = ref[k][mode]
        if "changed" in row:
            idx = row["changed"][:, None]
            table = table.gather(1, idx[:, :, None].expand(-1, 1, 4))
            score = score.gather(1, idx)
        valid = row["exact"]
        require(torch.equal(row["table"], table), "Wrong relation")
        require(row["out"].isfinite().all(), "Nonfinite")
        if valid.any():
            err = max(err, compare(row["out"][valid], score[valid]))
    record = {
        "prefixes": audit[-1]["prefixes"],
        "slots": sum(x["slots"] for x in audit),
        "firstPrefixes": audit[0]["prefixes"],
        "firstSlots": audit[0]["slots"],
        "initialBytes": audit[0].get("carry", 0),
        "revisionBytes": audit[-1].get("carry", 0),
        "maxError": err,
    }
    return out, record


def correctness(old, new, truth):
    a, b = (value > 0 for value in (old, new))
    left, right = a == truth, b == truth
    return {
        "before": int(left.sum()),
        "after": int(right.sum()),
        "pairedBefore": int(left.all(1).sum()),
        "pairedAfter": int(right.all(1).sum()),
        "fixed": int((~left & right).sum()),
        "lost": int((left & ~right).sum()),
    }


def replay(model):
    net, c, paths = setup(model)
    require(
        torch.equal(c["bound"], read.hw.bound(net, c["internal"])), "Bound mismatch"
    )
    inputs = generate(c)
    hashes = {key: digest(pack(data)) for key, data in inputs.items()}
    scenes = law.scene(fit.SEED, 1, ordinary=True)
    outputs = {scope: {m: [] for m in read.MODES} for scope in read.SCOPES}
    panels = {}
    for i, k in enumerate(law.PANELS):
        v = scenes[k]
        e = cw.evidence(v)
        tables = [cw.infer(h) for h in (e.original, e.measured)]
        require(torch.equal(tables[1], e.truth), "Wrong confirmed table")
        truth = cw.target(v.forced, e.truth[v.tools]) > 0
        baseline = inputs["tail"][i]
        ref = [reference(net, c, v, baseline["mass"], t[v.tools]) for t in tables]
        panels[k] = {}
        for m in read.MODES:
            x = correctness(ref[0][m], ref[1][m], truth)
            for scope in read.SCOPES:
                pred, x[scope] = verify_batch(
                    net,
                    c,
                    paths,
                    inputs[bundle(scope)][i],
                    m,
                    scope,
                    baseline,
                    ref,
                    tables,
                )
                outputs[scope][m].append(pred)
            panels[k][m] = x
    expected = {
        (scope, m): decisions_hash(torch.stack(rows[:WARM] + rows * (COUNT // 4)))
        for scope, d in outputs.items()
        for m, rows in d.items()
    }
    return hashes, panels, expected


def check(model, file):
    sealed = json.loads(Path(file).read_bytes())
    require(
        (sealed["system"], sealed["threads"], sealed["warm"], sealed["batches"])
        == ("Darwin", 1, WARM, COUNT),
        "Setup mismatch",
    )
    hashes, panels, expected = replay(model)
    timing = []
    for (rep, scope, m), entry in zip(schedule(), sealed["runs"], strict=True):
        require(
            (entry["round"], entry["scope"], entry["mode"]) == (rep, scope, m),
            "Order mismatch",
        )
        require(
            entry["model"] == sha(model) and entry["input"] == hashes[bundle(scope)],
            "Worker input or model mismatch",
        )
        require(entry["decisions"] == expected[scope, m], "Timed decisions mismatch")
        row = metrics(entry["totalNs"], entry["batchesNs"], entry["rssBytes"])
        require(all(entry[k] == v for k, v in row.items()), "Summary mismatch")
        hits = sum(
            d[m]["after"] if scope != "cycle" else 2 * (d[m]["before"] + d[m]["after"])
            for d in panels.values()
        )
        timing.append(
            {
                "round": rep,
                "mode": m,
                "scope": scope,
                "returnedCorrect": hits * (COUNT // 4),
                "nsPerCorrect": row["totalNs"] / (hits * (COUNT // 4)),
            }
        )
    return {
        "sealed": sha(file),
        "panels": panels,
        "verified": len(timing),
        "timing": timing,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    with torch.no_grad():
        result = {"measure": measure, "job": worker, "check": check}[sys.argv[1]](
            *sys.argv[2:]
        )
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
