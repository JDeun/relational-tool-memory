"""R5476. Paired deadline test for cached gate and up projections."""

import argparse
import json
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_confirmation_timing as base
import torch

from research.runtime.rtm_projected_interaction import ProjectedInteraction

pred = base.pred
SEED = 547601
REG = "dc5d97e41cafee7464f294db6b1c0ab913272460"
KINDS = (*base.KINDS, "projected", "projectedOff")
DEST = pred.ROOT / "rtm-autoresearch-5476-confirmation-projected.json"


def compare(records, setup):
    with patch.object(base, "KINDS", KINDS):
        summary = base.summarize(records)
    pairs = []
    for i, row in enumerate(records):
        assert row["panel"] == i // 5 and row["seed"] == pred.dual.train.SEEDS[i % 5]
        cost = {k["kind"]: sum(k["ns"]) for k in row["reads"]}
        pairs.append([cost["internal"], cost["projected"]])
    old, new = np.array(pairs, dtype=float).T
    median = float(np.median(old / new))
    valid = all(
        z["maxError"] < (1e-10 if name in ("relationOff", "projectedOff") else 1e-8)
        for name, z in summary.items()
    )
    return {
        "summary": summary,
        "medianSpeedup": median,
        "totalSpeedupWithSetup": float(old.sum() / (new.sum() + setup)),
        "valid": valid,
        "pass": valid and median >= 1.5 and summary["projected"]["ratio"][1] >= 0.9,
    }


@torch.no_grad()
def run(model):
    assert torch.get_num_threads() == 4
    rng = np.random.default_rng(SEED)
    panels = [base.prepare(i) for i in range(4)]
    names = list(pred.dual.base.NAMES)
    weights = []
    locks = pred.locks()[1]
    for k, seed in enumerate(pred.dual.train.SEEDS):
        source = pred.MODELS[1].output(seed)
        assert pred.sha(source) == locks[k]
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
    start = perf_counter_ns()
    projected = ProjectedInteraction(reader)
    setup = perf_counter_ns() - start

    def read(i, k, kind, warm=False):
        x, reference, _ = panels[i]
        route = {"projected": "internal", "projectedOff": "relationOff"}.get(kind, kind)
        chosen = projected if route != kind else reader
        n = 256 if warm else len(x)
        row = base.run_one(
            chosen, x[:n], route, weights[k][kind], reference[k, names.index(route), :n]
        )
        return {**row, "kind": kind}

    for kind in KINDS:
        read(0, 0, kind, True)
    records = []
    for i, (x, _, lock) in enumerate(panels):
        for k, seed in enumerate(pred.dual.train.SEEDS):
            runs = [read(i, k, KINDS[j]) for j in rng.permutation(len(KINDS))]
            records.append(
                {
                    "panel": i,
                    "seed": seed,
                    "rows": len(x),
                    "source": lock,
                    "reads": runs,
                }
            )
            print(i, seed, {r["kind"]: r["completed"][1] for r in runs}, flush=True)
    assert torch.equal(before, reader.base.net.ordinary())
    return {
        "run": 5476,
        "registration": REG,
        "seed": SEED,
        "limitsNsPerRow": base.LIMITS,
        "batch": 256,
        "ordinary": [6, 0],
        "threads": torch.get_num_threads(),
        "torch": torch.__version__,
        "setupNs": setup,
        "cacheBytes": projected.cache_bytes,
        "weights": locks.tolist(),
        "records": records,
        **compare(records, setup),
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
        out = run(args.model)
        with DEST.open("x") as fp:
            print(json.dumps(out, indent=2, sort_keys=True, allow_nan=False), file=fp)
    d = json.loads(DEST.read_text())
    assert d["registration"] == REG and d["ordinary"] == [6, 0]
    assert all(d[k] == v for k, v in compare(d["records"], d["setupNs"]).items())
    print(pred.sha(DEST), d["medianSpeedup"], d["pass"])
