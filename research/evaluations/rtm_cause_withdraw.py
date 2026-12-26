"""R918. Fork a prefix just before a single recheck and replay the next sixteen observations."""

import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np
import rtm_cause_carryover as prior
import torch

replay = prior.prior.experiment
audit, ret, trial, b = replay.audit, replay.ret, replay.trial, replay.b


def advance(state, row, reply):
    models, w = state
    obs, base, point, reported = row
    values = []
    for m in models:
        m.observe(obs, base)
        values.append(m.finish(point, reported, reply)[0][1::2].sum())
    w *= torch.stack([m.normalizer for m in models])
    w /= w.sum()
    return float(w @ torch.stack(values))


def initialize(weights, s, records, h, a, t, steps):
    source, inputs, _ = ret.rel.checks.causes.primary(weights, s, blind=True)
    scheduled = ret.rel.schedule(inputs)
    assert len(source.visible) == 32 and len(scheduled) == 8
    np.testing.assert_array_equal(scheduled, steps)
    ledger = {i: ret.rel.checks.read(source, i, "degraded") for i in scheduled}
    split, g = s["split"], s["group"]
    u, v = replay.checks.replay.pair.PAIRS[h]
    selected = [records[split, (g + 3 * u) % 8][0], records[split, (g + 5 * v) % 8][1]]
    prior0 = weights.prior
    other = weights.posterior([selected[1 - a]])[0]
    first = weights.posterior([selected[a]])[0] if t else prior0
    product = first * other / prior0
    z = product.sum()
    state = (
        [ret.rel.learn.FIXED(start, prior0) for start in (first, product / z)],
        first.new_tensor([1.0, float(z)]),
    )
    return state, inputs, ledger


def group(weights, s, records, h, a, t, steps, early, baseline):
    state, inputs, ledger = initialize(weights, s, records, h, a, t, steps)
    paths = []
    error = 0.0
    for i, row in enumerate(inputs[2]):
        if i in ledger:
            saved = deepcopy(state)
            removed = deepcopy(saved)
            values = [advance(removed, row, None)]
            assert abs(values[0] - early[len(paths)]) <= 1e-10
            # Replay the retained individual evidence from the snapshot, never from a future state.
            restored = deepcopy(saved)
            error = max(error, abs(advance(restored, row, ledger[i]) - baseline[i]))
            for j in range(i + 1, min(i + 17, 64)):
                values.append(advance(removed, inputs[2][j], ledger.get(j)))
                error = max(
                    error,
                    abs(advance(restored, inputs[2][j], ledger.get(j)) - baseline[j]),
                )
            paths.append(values)
        error = max(error, abs(advance(state, row, ledger.get(i)) - baseline[i]))
    assert error <= 1e-10 and len(paths) == 8
    return paths, error


def build(folder, version=918, runner=group):
    assert (version == 918 and runner is group) or (
        version == 919 and runner is not group
    )
    raw, local = prior.read(913, "914-local")
    full, archive = prior.read(915, "915-reliability")
    step = raw[..., 0].astype(int)
    baseline = full[..., 0, 1:6:2].sum(-1)
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    rows = []
    for i, v, arc in audit.sources():
        path = folder / f"r{version}-{v}.json.gz"
        key = trial.digest(
            (arc["seal"], weights.digest, local["inputs"], archive["inputs"])
        )
        if path.exists():
            part = b.fresh.read(path)
            assert part["source"] == key
        else:
            values = []
            with audit.active(v):
                h, a, t = audit.assignment(i, arc["sealed"])
                for run in replay.checks.replay.pilot.study.RUNS:
                    audit.provider.select_fixture(run)
                    scopes = arc["sealed"]["data"]["groups"][str(run)]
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
                        j = len(values)
                        values.append(
                            runner(
                                weights,
                                s,
                                records,
                                h[j],
                                a[j],
                                t[j],
                                step[i, j],
                                raw[i, j, :, 3],
                                baseline[i, j],
                            )
                        )
            part = {
                "version": v,
                "source": key,
                "paths": [a for a, _ in values],
                "restoredMax": max(e for _, e in values),
            }
            b.fresh.write(path, part)
        assert len(part["paths"]) == 32 and part["restoredMax"] <= 1e-10
        rows.append(part)
        print(v, trial.digest(part), flush=True)
    data = {"run": version, "from": [local["inputs"], archive["inputs"]], "sets": rows}
    b.fresh.write(folder / f"r{version}.json.gz", data)
    print(trial.digest(data))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, required=True)
    torch.set_num_threads(1)
    build(parser.parse_args().folder)
