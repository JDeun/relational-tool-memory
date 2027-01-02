"""R928. Withdraw either of two chosen replies without reselecting the historical pair."""

import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np
import rtm_recheck_robust as robust
import torch

p, b, trial = robust.p, robust.b, robust.trial
audit, history = p.budget.audit, p.budget.history
fresh = robust.fresh
RAW = robust.ROOT / "rtm-autoresearch-928-paths.json.gz"


def replay(initial, rows, visible):
    state = deepcopy(initial)
    return np.array(
        [history.advance(state, row, visible.get(i)) for i, row in enumerate(rows)]
    )


def group(initial, rows, chosen, expected):
    (a, x), (c, y) = sorted(chosen.items())
    assert 0 <= a < c < 64
    results = []
    for subset in ({}, {a: x}, {c: y}, chosen):
        results.append(replay(initial, rows, subset))
    none, first, second, both = results
    for v in (first, second, both):
        np.testing.assert_array_equal(v[:a], none[:a])
    np.testing.assert_array_equal(first[:c], both[:c])
    np.testing.assert_array_equal(second[:c], none[:c])
    drift = float(np.abs(np.stack([none, both]) - expected).max())
    assert drift <= 1e-10
    return {"steps": [a, c], "paths": np.stack(results).tolist(), "maxDrift": drift}


def build(folder):
    lock, rows, control, archive = robust.prepare()
    assert lock == b.fresh.read(robust.LOCK)
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    entries = [(v, arc["sealed"], audit.active) for _, v, arc in audit.sources()]
    entries.extend(
        (v, archive["entries"][str(v)], fresh.fresh.active)
        for v in fresh.inputs.VERSIONS
    )
    sets = []
    for i, (v, entry, active) in enumerate(entries):
        path = folder / f"r928-{v}.json.gz"
        start = i * 32
        idx = control["value"][start : start + 32]
        key = trial.digest([entry, weights.digest, idx.tolist(), lock["source"]])
        if path.exists():
            doc = b.fresh.read(path)
            assert doc["key"] == key and doc["version"] == v
        else:
            cells = []
            with active(v):
                h, a, t = audit.assignment(i, entry)
                for run in audit.signed.study.study.RUNS:
                    audit.provider.select_fixture(run)
                    scopes = entry["data"]["groups"][str(run)]
                    records = {
                        (s["split"], s["group"]): audit.provider.calibration_masks(
                            s["meta"],
                            s["events"] + [s["donor"]],
                            s["split"],
                            s["group"],
                        )
                        for s in scopes
                    }
                    for s in scopes:
                        j = len(cells)
                        row = rows[start + j]
                        steps = row["steps"]
                        initial, inputs, ledger = history.initialize(
                            weights, s, records, h[j], a[j], t[j], steps
                        )
                        selected = {steps[n]: ledger[steps[n]] for n in p.PAIRS[idx[j]]}
                        expected = np.array([row["none"], row["p"][idx[j]]])
                        cells.append(group(initial, inputs[2], selected, expected))
            assert len(cells) == 32
            doc = {"version": v, "key": key, "cells": cells}
            b.fresh.write(path, doc)
        print(v, trial.digest(doc), flush=True)
        sets.append(doc)
    target = folder / "r928.json.gz"
    assert not target.exists()
    b.fresh.write(
        target,
        {
            "run": 928,
            "sets": sets,
            "source": lock["source"],
            "choice": control["value"].tolist(),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, required=True)
    torch.set_num_threads(1)
    build(parser.parse_args().folder)
