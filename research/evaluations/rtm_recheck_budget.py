"""R921. Replay all two-check paths. Decision nodes contain only the evidence so far."""

import argparse
from copy import copy, deepcopy
from itertools import combinations
from pathlib import Path

import numpy as np
import rtm_cause_mixture as training
import rtm_cause_withdraw as history
import torch

b, trial, audit = history.b, history.trial, history.audit
ROOT = training.ROOT
PAIRS = tuple(combinations(range(8), 2))
NODES = tuple((first, j) for j in range(8) for first in range(-1, j))
VERSIONS = (*training.TRAIN, *audit.VERSIONS)


def joint(state, row):
    table, base, point, observed = row
    assert observed in (0, 1)
    normal = (state.fixed + state.waiting) @ table
    changed = state.active[0].sum((0, 1)) @ table
    fault = (state.active[1] * table.sum(1)).sum((0, 2)) @ base
    by_cause = torch.stack([normal, changed, fault])
    raw = ((torch.arange(16) >> point) & 1) != observed
    conflict = state.error + (1 - 2 * state.error) * raw.double()
    z = (
        torch.stack([by_cause * (1 - conflict), by_cause * conflict], 1)
        .reshape(3, 2, 8, 2)
        .sum(2)
    )
    return (z / z.sum()).numpy()


def update(state, row, reply):
    table, base, point, observed = row
    state.observe(table, base)
    mass = state.finish(point, observed, reply)[0]
    return float(mass[1::2].sum())


def tree(initial, rows, ledger):
    # The transition and observation maps are linear in the unnormalized starting mass.
    # Mixing the two lanes with their evidence weights is exact. Check against both lanes below.
    models, w = initial
    start = (w @ torch.stack([m.fixed + m.waiting for m in models])) / w.sum()
    seed = history.ret.rel.learn.FIXED(start, models[0].entry.sum(0)[0])
    node, archive = {}, {}

    def visit(state, chosen, past):
        out = list(past)
        for i in range(len(past), 64):
            if i in ledger and len(chosen) < 2:
                j = candidate[i]
                key = (chosen[0] if chosen else -1, j)
                z = joint(state, rows[i])
                node[key] = z
                # observe() replaces all working tensors before finish() changes them.
                fork = copy(state)
                pred = update(fork, rows[i], ledger[i])
                d = int(ledger[i] != rows[i][3])
                assert abs(pred - z[:, d, 1].sum() / z[:, d, :].sum()) < 1e-10
                visit(fork, (*chosen, j), [*out, pred])
            p = update(state, rows[i], None)
            if i in ledger and len(chosen) < 2:
                assert abs(p - z[..., 1].sum()) < 1e-10
            out.append(p)
        archive[chosen] = out

    candidate = {v: j for j, v in enumerate(sorted(ledger))}
    visit(seed, (), [])
    assert set(node) == set(NODES) and len(archive) == 37
    return (
        np.stack([node[k] for k in NODES]),
        np.asarray([archive[k] for k in PAIRS]),
        np.asarray(archive[()]),
    )


def group(weights, s, records, h, a, t, ref):
    steps = [i for i, row in enumerate(s["rows"]) if "degraded" in row]
    initial, inputs, ledger = history.initialize(weights, s, records, h, a, t, steps)
    x, p, none = tree(initial, inputs[2], ledger)
    original = deepcopy(initial)
    all8 = [
        history.advance(original, row, ledger.get(i)) for i, row in enumerate(inputs[2])
    ]
    assert len(steps) == 8 and np.all(np.diff(steps) > 0)
    np.testing.assert_allclose(all8, ref, atol=1e-10, rtol=0)
    # Recompute with the original two-lane implementation, including the last and first pairs.
    for pair in [(), (0, 1), (2, 6), (6, 7)]:
        state = deepcopy(initial)
        visible = {steps[k]: ledger[steps[k]] for k in pair}
        seq = [
            history.advance(state, row, visible.get(i))
            for i, row in enumerate(inputs[2])
        ]
        np.testing.assert_allclose(
            seq, p[PAIRS.index(pair)] if pair else none, atol=1e-10, rtol=0
        )
    for k, (i, j) in enumerate(PAIRS):
        assert np.array_equal(p[k, : steps[i]], none[: steps[i]])
        assert np.array_equal(p[k, : steps[j]], p[PAIRS.index((i, 7)), : steps[j]])
    np.testing.assert_allclose(x.sum((1, 2, 3)), 1.0, atol=1e-12, rtol=0)
    assert np.isfinite(p).all() and x.min() >= 0
    return {
        "steps": steps,
        "x": x.tolist(),
        "p": p.tolist(),
        "none": none.tolist(),
        "all": all8,
    }


def generate(weights, i, entry, flags, ref):
    cells = []
    for run in training.replay.pilot.study.RUNS:
        audit.provider.select_fixture(run)
        scopes = entry["data"]["groups"][str(run)]
        records = {
            (s["split"], s["group"]): audit.provider.calibration_masks(
                s["meta"], s["events"] + [s["donor"]], s["split"], s["group"]
            )
            for s in scopes
        }
        for s in scopes:
            g = len(cells)
            h, a = (g + i) % 4, (g // 4 + i) % 2
            cells.append(group(weights, s, records, h, a, flags[g], ref[g]))
    assert len(cells) == 32
    return cells


def build(folder, only):
    previous = b.fresh.read(ROOT / "rtm-autoresearch-911-inputs.json.gz")
    assert (
        trial.digest(previous)
        == "5c3954392066b12598d721a091428881d2cf246699789fb3997a285b31c78357"
    )
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    held = {i + 4: (v, arc) for i, v, arc in audit.sources()}
    sets = []
    for i, v in enumerate(VERSIONS):
        if only and v not in only:
            continue
        ref = np.asarray(previous["sets"][i]["x"])[..., 1].sum(-1)
        if i < 4:
            family, entry = (
                training.study.check.sources(str(v))
                if i < 3
                else (training.study.probe, audit.signed.trial.update.read(v)["sealed"])
            )
            ctx = family.fresh_domains
        else:
            assert held[i][0] == v
            entry = held[i][1]["sealed"]

            def ctx(v=v):
                return audit.active(v)

        path = folder / f"r921-{v}.json.gz"
        key = trial.digest([entry, weights.digest, ref.tolist()])
        if path.exists():
            row = b.fresh.read(path)
            assert row["source"] == key and row["version"] == v
        else:
            if i < 4:
                flags = training.study.check.receipts(family, entry)
                g = np.arange(32)
                flags = flags[g, (g + i) % 4, (g // 4 + i) % 2]
            with ctx():
                if i >= 4:
                    _, _, flags = audit.assignment(i - 4, entry)
                cells = generate(weights, i, entry, flags, ref)
            row = {"version": v, "source": key, "cells": cells}
            b.fresh.write(path, row)
        sets.append(row)
        print(v, trial.digest(row), flush=True)
    if only:
        return
    full, doc = history.prior.read(915, "915-reliability")
    p = np.array([[s["none"] for s in r["cells"]] for r in sets[4:]])
    np.testing.assert_allclose(p, full[..., 3, 1:6:2].sum(-1), atol=1e-10, rtol=0)
    data = {
        "run": 921,
        "sets": sets,
        "trainIDs": previous["trainIDs"],
        "heldIDs": previous["heldIDs"],
        "reference": doc["inputs"],
    }
    b.fresh.write(folder / "r921.json.gz", data)
    print(trial.digest(data))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--only", type=int, nargs="+", choices=VERSIONS)
    torch.set_num_threads(1)
    args = parser.parse_args()
    build(args.folder, args.only)
