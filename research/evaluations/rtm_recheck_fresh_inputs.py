"""R923–926. Form blinded decision trees and replay the original training-only controls."""

import argparse
from pathlib import Path

import numpy as np
import rtm_recheck_budget_learn as learn
import rtm_recheck_fresh as fresh
import torch

policy, b, trial, ROOT = learn.policy, learn.b, learn.trial, learn.ROOT
budget = policy.budget
audit = budget.audit
VERSIONS = tuple(fresh.COHORTS)


def historical():
    ids = audit.trial.inputs.historical()
    _, key = audit.trial.published()
    for v in audit.trial.inputs.VERSIONS:
        archive = b.fresh.read(audit.trial.outcome_path(v))
        assert archive["seal"] == key and archive["run"] == v
        ids.update(
            r["receipt"]["attempt"]
            for rows in archive["outcomes"].values()
            for r in rows
        )
    assert len(ids) == 45312
    return ids


def build(v, data):
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    i = VERSIONS.index(v)
    with fresh.active(v):
        replay = audit.signed.study.study.collect(weights, data["groups"])
        assert (
            replay["attempts"] == data["attempts"] and replay["novel"] == data["novel"]
        )
        np.testing.assert_allclose(replay["traces"], data["traces"], atol=1e-10, rtol=0)
        entry = {"data": data}
        h, a, flags = audit.assignment(i, entry)
        assert (flags.reshape(4, 8).sum(-1) == 4).all()
        reference = []
        for run in budget.training.replay.pilot.study.RUNS:
            audit.provider.select_fixture(run)
            scopes = data["groups"][str(run)]
            records = {
                (s["split"], s["group"]): audit.provider.calibration_masks(
                    s["meta"], s["events"] + [s["donor"]], s["split"], s["group"]
                )
                for s in scopes
            }
            for s in scopes:
                j = len(reference)
                x = budget.training.replay.condition(weights, s, records, h[j], a[j])
                reference.append(x[:, int(flags[j]), :, 1].sum(-1))
        cells = budget.generate(weights, i + 4, entry, flags, np.stack(reference))
    return {"version": v, "data": data, "matched": flags.tolist(), "cells": cells}


def choices(rows):
    frozen = b.fresh.read(learn.LOCK)
    assert (
        trial.digest(frozen)
        == "57cff4f883485d9a5e1ac458df14563e2d551961398b620d01d88adb35f7f43f"
    )
    learned = b.fresh.read(ROOT / "rtm-autoresearch-922-choices.json.gz")
    assert (
        trial.digest(learned)
        == "aa1b825e5367dcd1bd63e1d505c019f0ecd8a167c519091e8f99930c333b7425"
    )
    prices = {k: np.asarray(v) for k, v in frozen["training"]["prices"].items()}
    pair = int(np.argmin(frozen["training"]["pairLoss"]))
    x = np.asarray([s["x"] for s in rows])
    assert x.shape == (128, 36, 3, 2, 2)
    policy_map = policy.margins(x, prices)
    selected = {k: policy.rank(v) for k, v in policy_map.items()}
    selected.update(
        first=np.zeros(128, int), last=np.full(128, 27), trainingPair=np.full(128, pair)
    )
    m, d = learn.fit.tensors(learn.encode(x[:, learn.ACTIVE]), "cpu")
    for name, fn in (
        ("linear", learn.model.linear),
        ("bilinear", learn.model.bilinear),
    ):
        w = torch.tensor(learned["training"][name]["matrix"], dtype=torch.float32)
        scores = (fn(m, d, w).sigmoid() - 0.5).numpy().reshape(128, 27)
        selected[name] = learn.expand(x, prices, scores)
    return {k: v.tolist() for k, v in selected.items()}


def prepare(folder, v):
    target = folder / f"r{v}-tree.json.gz"
    data = b.fresh.read(folder / f"r{v}-unlabelled.json.gz")
    result = build(v, data)
    b.fresh.write(target, result)
    print(v, trial.digest(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cohort", type=int, choices=VERSIONS, required=True)
    parser.add_argument("--folder", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    prepare(args.folder, args.cohort)
