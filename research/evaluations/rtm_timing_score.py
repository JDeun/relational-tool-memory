"""R1112–14. Effect of a timing-aware readout relative to timing alone."""

import argparse
from pathlib import Path

import numpy as np
import rtm_timing_forecast as trial
import torch

b, digest = trial.b, trial.digest
e = trial.evaluate
old = e.previous
direct = old.direct
LOCKS = {
    1112: "e41b2f564a4ce0e1949b872fd6411591200aae91663228bc90b69abe9224f9ef",
    1113: "7e9bc306d4f5df90eb257d094ac6ee3c62d69375e270a46c41161ff9cc78012b",
}
CANONICAL = "6eb103bc950deb4ee29f7b5220645fd449be0f5cd21c6a87d80421db2148e585"


def include(controls, extra):
    assert not controls.keys() & extra.keys()
    controls.update({k: np.asarray(p) for k, p in extra.items()})


def select(values, model):
    return {
        k: v
        for k, v in values.items()
        if not any(m in k for m in trial.replay.models if m != model)
    }


def compare(controls, name, x, y, t, phase, novel):
    preds = controls[name]
    baseline = controls["shape_prior_timing"]
    np.testing.assert_array_equal(controls["removed"], x[..., 1].sum(-1))
    assert all(
        p.shape == y.shape and 0 <= p.min() <= p.max() <= 1 for p in controls.values()
    )
    rivals = {k: ((p - y) ** 2).mean((1, 2)) for k, p in controls.items() if k != name}
    row = direct.compare(
        preds, baseline, y, t, phase, novel, rivals, original=controls["removed"]
    )
    for z in row["panels"].values():
        z["best"] = min(z["margins"], key=z["margins"].get)
        assert abs(z["gain"] - z["margins"]["shape_prior_timing"]) < 1e-12
    return row | {"candidate": name, "controls": len(rivals)}


def inputs(folder, proofs=None, key=None):
    assert trial.source.prepare(folder) == b.fresh.read(trial.source.PATH)
    locks = LOCKS.copy()
    if proofs:
        assert key
        locks[1114] = key
    docs = {}
    for run, lock in locks.items():
        doc = b.fresh.read(trial.archive(run))
        assert digest(doc) == lock and doc == trial.prepare(run, proofs)
        docs[run] = doc
    shared, carried, policy, gates = old.load(folder, True, CANONICAL)
    extra, hashes = e.sensitivity()
    include(shared, extra)
    regular = b.fresh.read(e.study.PATH)
    assert digest(regular) == e.LOCK
    include(shared, regular["predictions"])
    _, x, t, y, phase, novel = direct.load()
    per_model = {}
    for m in trial.replay.models:
        per_model[m] = old.individual(
            m, carried[m + "_current"], True, x, policy, gates
        )
    return docs, shared, carried, per_model, hashes, (x, y, t, phase, novel)


def controls_for(shared, carried, per_model, docs, run, model):
    controls = shared.copy()
    include(controls, select(carried, model))
    if model is not None:
        include(controls, per_model[model])
    for k in range(1112, run + 1):
        values = {f"r{k}_{n}": p for n, p in docs[k]["predictions"].items()}
        include(controls, select(values, model))
    return controls


def report(folder, proofs=None, key=None):
    docs, shared, carried, per_model, hashes, items = inputs(folder, proofs, key)
    x, y, t, phase, novel = items
    results = {}
    for run, doc in docs.items():
        rows = {}
        keys = [] if run == 1114 else [None]
        if run != 1113:
            keys.extend(trial.replay.models)
        for m in keys:
            controls = controls_for(shared, carried, per_model, docs, run, m)
            name = f"r{run}_{m or 'canonicalBilinear'}_both"
            result = compare(controls, name, x, y, t, phase, novel)
            if m:
                meta = doc["proofs"][m]
                result.update(meta)
                result["pass"] = result["pass"] and meta["valid"]
            rows[m or "direct"] = result
        results[str(run)] = {
            "forecasts": digest(doc),
            "rows": rows,
            "pass": all(r["pass"] for r in rows.values()),
        }
    return {
        "inputs": trial.TRAIN,
        "timing": hashes["1110"],
        "heldTargets": y.size,
        "newTargets": 0,
        "removed": "shape_prior_timing",
        "results": results,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--proofs", type=Path)
    parser.add_argument("--digest")
    args = parser.parse_args()
    assert bool(args.digest) == bool(args.proofs)
    b.decoder.print_report(report(args.folder, args.proofs, args.digest))
