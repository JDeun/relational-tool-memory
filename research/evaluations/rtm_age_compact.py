"""R1072. Exact two-state marginalization of one unreliable confirmation slot."""

import os
from time import perf_counter_ns

import numpy as np
import rtm_age_reassess as full
import torch

age = full.age


def compact(args, rate=full.RATE, *, joint_out=None):
    first, prior, rows, ledger, h = args
    assert 0 <= len(ledger) * rate < 1
    n, k = len(rows), len(first)
    before = np.stack([first, np.zeros_like(first)])
    recovered = np.zeros_like(before)
    temp = np.zeros((n, k))
    change = np.zeros((2, n, k))
    fault = np.zeros_like(change)
    out = np.empty((n, 2))
    started = 0
    ends = h[0, 1, :n, None]
    for t, row in enumerate(rows):
        confirmed = ledger.get(t)
        obs, base, same = age.decode(row, confirmed, 0.01)
        # Unseen replies still occupy a slot after withdrawal. Their likelihood is 1.
        enter = 0.0
        if t in ledger:
            enter = rate / (1 - rate * started)
            started += 1
        cross = enter * (1.0 if confirmed is None else 0.5)
        keep = (1 - enter) * same
        transition = np.array([[keep, 0], [cross, same]])
        pred = temp @ obs
        evidence = pred.sum(-1)
        usual = transition @ ((before + recovered) @ obs + change.sum(-1) @ pred)
        # The faulty inspection branch sends a recheck to the retained rule.
        fault *= evidence[None, :, None]
        f = fault.sum(1) @ base
        if enter:
            free = age.decode(row, None, 0.01)[1]
            f[1] += cross * (fault[0].sum(0) @ free)
            f[0] *= 1 - enter
        joint = usual + f
        norm = joint.sum()
        assert norm > 0
        if joint_out is not None:
            joint_out[t] = np.stack([usual, f], axis=1) / norm
        out[t] = joint[:, 1].sum() / norm, joint[1].sum() / norm
        prob = obs.sum(-1)
        before = (transition @ before) * prob / norm
        recovered = (transition @ recovered) * prob / norm
        change[1] = same * change[1] + cross * change[0]
        change[0] *= keep
        change *= evidence[None, :, None] / norm
        base_prob = base.sum(1)
        fault[1] *= base_prob
        if enter:
            fault[1] += cross * fault[0] * free.sum(1)
            fault[0] *= 1 - enter
        fault[0] *= base_prob
        fault /= norm
        temp *= prob
        np.divide(temp, evidence[:, None], out=temp, where=evidence[:, None] > 0)
        recovered += ((change + fault) * ends).sum(1)
        for active in (change, fault):
            active[:, 1:] = active[:, :-1] * (1 - ends[:-1])
            active[:, 0] = 0.5 * h[0, 0, t] * before
        temp[1:] = temp[:-1].copy()
        temp[0] = prior
        before *= 1 - h[0, 0, t]
        mass = (before + recovered).sum(1) + (change + fault).sum((1, 2))
        assert abs(mass.sum() - 1) < 1e-10 and abs(mass[1] - out[t, 1]) < 1e-10
    return out.T


def reference(args, rate=full.RATE):
    _, p, w = full.paths(args, rate)
    return np.stack(
        [
            (p * w).sum(0),
            (
                w[1:]
                * (np.arange(p.shape[1])[None, :] >= np.array(sorted(args[3]))[:, None])
            ).sum(0),
        ]
    )


def measure(args):
    names = ("single", "nine", "two")
    times = {k: [] for k in names}
    for i in range(-1, 5):
        for j in range(3):
            pos = (j + i) % 3
            fn = (full.single, reference, compact)[pos]
            start = perf_counter_ns()
            fn(args)
            elapsed = perf_counter_ns() - start
            if i >= 0:
                times[names[pos]].append(elapsed)
    return times | {"ratio": float(np.median(times["two"]) / np.median(times["nine"]))}


def report(expected):
    settings = {
        key: os.environ.get(key)
        for key in (
            "OMP_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
            "MKL_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
        )
    }
    assert set(settings.values()) == {"1"}
    doc = full.b.fresh.read(full.PATH)
    assert full.score.digest(doc) == expected and doc["source"] == full.EVAL
    pred = np.array(doc["forecasts"]["reassess"])
    past = np.array(doc["posterior"])[:, 1:, :]
    target = np.arange(64)[None, None, :] >= np.asarray(doc["steps"])[..., None]
    consumed = (past * target).sum(1)
    errors = np.zeros(2)
    cases = []
    for j, ((i, g), args) in enumerate(full.cases(range(20))):
        errors = np.maximum(
            errors, abs(compact(args) - np.stack([pred[j], consumed[j]])).max(1)
        )
        if i < 4 and g == 0:
            cases.append(args)
    assert j == 191 and len(cases) == 4
    assert errors.max() <= 1e-10, errors
    measurements = {
        v: measure(args)
        for v, args in zip(full.replay.trial.versions[:4], cases, strict=True)
    }
    return {
        "run": 1072,
        "source": expected,
        "newTargets": 0,
        "heldTargets": int(pred.size),
        "errors": errors.tolist(),
        "threads": settings,
        "nanoseconds": measurements,
        "pass": all(v["ratio"] <= 0.5 for v in measurements.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    full.b.decoder.print_report(report(full.LOCK))
