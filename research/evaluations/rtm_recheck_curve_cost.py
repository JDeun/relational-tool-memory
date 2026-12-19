"""R1066. Measure real filter calls on fixed observations, excluding model readout."""

from os import environ
from time import perf_counter

import numpy as np
import rtm_recheck_curve_planes as planes
import torch

curve = planes.curve
replay, b, source = curve.replay, curve.b, curve.source


def plans():
    even = np.arange(256)[curve.size % 2 == 0]
    balanced = np.r_[even[curve.size[even] != 4], planes.design()]
    assert len(set(even)) == 128 and len(set(balanced)) == 72
    return {"single": np.array([255]), "exact": even, "balanced": balanced}


def prepare():
    h, _ = source.learn()
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    entries, key = source.trial.load()
    assert key == b.fresh.read(source.PATH)["pairedSource"]
    result = []
    for i, v in enumerate(source.trial.versions[:4]):
        item = entries[str(v)]
        with source.trial.rep.active(v):
            gen = source.plan.select.initial_states(weights, item, i, [True] * 16, 1)
            for j, (initial, rows, ledger) in enumerate(gen):
                if not item["matched"][j]:
                    continue
                model = source.plan.select.state(initial)
                items = [
                    (obs.numpy(), base.numpy(), point, w)
                    for obs, base, point, w in rows
                ]
                result.append(
                    (
                        v,
                        j,
                        (model.fixed + model.waiting).numpy(),
                        model.entry.sum(0)[0].numpy(),
                        items,
                        ledger,
                        model.error,
                        h[3:],
                    )
                )
                break
    assert len(result) == 4
    return result


def measure(record, ids, ref):
    _, _, first, prior, rows, ledger, error, h = record
    steps = sorted(ledger)
    begin = perf_counter()
    values = []
    for mask in ids:
        keep = {t: ledger[t] for i, t in enumerate(steps) if mask & (1 << i)}
        z = source.age.filter_age(first, prior, rows, keep, error, h)
        values.append(z[0, :, :, 1].sum(-1).clip(0, 1))
    p = np.stack(values)
    if len(ids) > 1:
        means = np.stack([p[curve.size[ids] == j].mean(0) for j in range(0, 9, 2)], -1)
        curve.encode(means)
    elapsed = perf_counter() - begin
    err = float(np.abs(p - ref[ids]).max())
    assert err < 1e-10
    return elapsed, err


def report():
    assert all(
        environ[k] == "1"
        for k in (
            "OMP_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
            "MKL_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
        )
    )
    assert b.decoder.sha256_file(replay.PATH) == curve.EVAL
    with np.load(replay.PATH, allow_pickle=False) as f:
        refs = f["p"][::8][:4]
    cases = plans()
    keys = list(cases)
    ratios, overhead, stats = [], [], []
    for data, ref in zip(prepare(), refs, strict=True):
        ms = {k: [] for k in cases}
        err = max(measure(data, idx, ref)[1] for idx in cases.values())
        for shift in range(3):
            for k in keys[shift:] + keys[:shift]:
                t, d = measure(data, cases[k], ref)
                err = max(err, d)
                ms[k].append(1000 * t)
        med = {k: float(np.median(row)) for k, row in ms.items()}
        ratios.append(med["balanced"] / med["exact"])
        overhead.append(med["balanced"] / med["single"])
        stats.append(
            {"run": data[0], "row": data[1], "ms": ms, "medianMs": med, "error": err}
        )
    return {
        "run": 1066,
        "source": curve.EVAL,
        "newTargets": 0,
        "stats": stats,
        "ratio": ratios,
        "overhead": overhead,
        "medianRatio": float(np.median(ratios)),
        "medianOverhead": float(np.median(overhead)),
        "reduced": bool(max(ratios) < 1 and np.median(ratios) < 0.7),
        "slow": min(overhead) > 30,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report())
