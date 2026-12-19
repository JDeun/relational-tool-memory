"""R5474. Label-free CPU deadlines on the archived R5264 Qwen reads."""

import argparse
import json
import platform
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import rtm_carry_online_budget_variance_export as export
import rtm_carry_online_budget_variance_seal as archive
import torch

pred = export.pred
REG = "1d6bf05f3e0e0f487ef4eb31fc5b5e1b33e83869"
SEED = 547401
KINDS = ("internal", "relationOff", "direct", "linearized")
LIMITS = (250000, 500000, 1000000)
DEST = pred.ROOT / "rtm-autoresearch-5474-confirmation-timing.json"


def completed(rows, elapsed):
    if (
        rows <= 0
        or len(elapsed) != (rows + 255) // 256
        or not all(type(x) is int and x > 0 for x in elapsed)
    ):
        raise ValueError("Expected one positive integer duration per batch")
    sizes = np.minimum(np.arange(1, len(elapsed) + 1) * 256, rows)
    times = np.cumsum(elapsed)
    return [int(sizes[times <= rows * limit].max(initial=0)) for limit in LIMITS]


def prepare(i):
    source = pred.output(i)
    lock = json.loads(archive.SEAL.read_text())["files"][
        str(source.resolve().relative_to(archive.REPO))
    ]
    assert pred.sha(source) == lock
    _, doc, _, x = export.load(i)
    x = torch.from_numpy(x)
    assert x.shape == (len(x), 2, 8) and len(x) > 256
    return x, doc["scores"][1], lock


def run_one(reader, x, kind, w, expected):
    route = pred.dual.fit.base.rank.route(kind)
    outputs = []
    elapsed = []
    for batch in x.split(256):
        start = perf_counter_ns()
        v = pred.dual.read(reader, batch, w, route)
        elapsed.append(perf_counter_ns() - start)
        outputs.append(v)
    result = torch.cat(outputs).numpy()
    assert result.shape == expected.shape == (len(x), 2)
    err = float(abs(result - expected).max())
    assert err < (1e-10 if kind == "relationOff" else 1e-8), (kind, err)
    return {
        "kind": kind,
        "ns": elapsed,
        "completed": completed(len(x), elapsed),
        "maxError": err,
    }


def summarize(records):
    if len(records) != 20:
        raise ValueError("Four panels by five training orders required")
    summary = {}
    for kind in KINDS:
        rows = []
        latency = []
        complete = []
        errors = []
        for trial in records:
            data = trial["reads"]
            assert sorted(a["kind"] for a in data) == sorted(KINDS)
            row = next(a for a in data if a["kind"] == kind)
            n = trial["rows"]
            assert completed(n, row["ns"]) == row["completed"]
            complete.append(row["completed"])
            rows.append(n)
            latency.append(sum(row["ns"]) / n)
            errors.append(row["maxError"])
        summary[kind] = {
            "ratio": (np.sum(complete, 0) / sum(rows)).tolist(),
            "missedPanels": (np.array(complete) < np.array(rows)[:, None])
            .sum(0)
            .tolist(),
            "medianNsPerRow": float(np.median(latency)),
            "maxError": max(errors),
        }
    return summary


@torch.no_grad()
def run(model):
    assert torch.get_num_threads() == 4
    rng = np.random.default_rng(SEED)
    data = [prepare(i) for i in range(4)]
    names = list(pred.dual.base.NAMES)
    assert names == ["internal", "direct", "mixed", "mlp", "linearized", "relationOff"]
    weights = []
    for k, seed in enumerate(pred.dual.train.SEEDS):
        source = pred.MODELS[1].output(seed)
        assert pred.sha(source) == pred.locks()[1, k]
        with np.load(source) as z:
            weights.append(
                {
                    kind: torch.from_numpy(
                        z["w_direct" if kind == "direct" else "w_internal"]
                    )
                    for kind in KINDS
                }
            )
    with torch.enable_grad():
        reader = pred.model.net.Reader(model)
    before = reader.base.net.ordinary()
    assert before.shape == (6, 248320)
    for kind in KINDS:
        run_one(
            reader,
            data[0][0][:256],
            kind,
            weights[0][kind],
            data[0][1][0, names.index(kind), :256],
        )
    records = []
    for i, (x, reference, lock) in enumerate(data):
        for k, seed in enumerate(pred.dual.train.SEEDS):
            runs = []
            for j in rng.permutation(4):
                kind = KINDS[j]
                runs.append(
                    run_one(
                        reader,
                        x,
                        kind,
                        weights[k][kind],
                        reference[k, names.index(kind)],
                    )
                )
            records.append(
                {
                    "panel": i,
                    "seed": seed,
                    "rows": len(x),
                    "source": lock,
                    "reads": runs,
                }
            )
            print(i, seed, [a["completed"][1] for a in runs], flush=True)
    assert torch.equal(before, reader.base.net.ordinary())
    return {
        "run": 5474,
        "registration": REG,
        "random": SEED,
        "limitsNsPerRow": LIMITS,
        "batch": 256,
        "ordinary": [6, 0],
        "threads": torch.get_num_threads(),
        "torch": torch.__version__,
        "platform": [platform.system(), platform.release(), platform.machine()],
        "weights": pred.locks()[1].tolist(),
        "summary": summarize(records),
        "records": records,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--model", type=Path)
    args = p.parse_args()
    if args.model:
        if DEST.exists():
            raise FileExistsError(DEST)
        torch.set_num_threads(4)
        doc = run(args.model)
        with DEST.open("x") as out:
            print(json.dumps(doc, sort_keys=True, indent=2, allow_nan=False), file=out)
    saved = json.loads(DEST.read_text())
    assert saved["registration"] == REG and saved["summary"] == summarize(
        saved["records"]
    )
    print(DEST.name, pred.sha(DEST), saved["summary"])
