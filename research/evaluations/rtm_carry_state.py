"""R1100. Preserve the retained rule when propagating learned cause evidence."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_aligned_score as aligned
import rtm_carry_factors as factors
import torch

root, b, PATH = factors.root, factors.b, factors.PATH


def kernel(
    data,
    scores,
    *,
    onset=None,
    likelihood_out=None,
    duration=None,
    restart=None,
    observation_out=None,
):
    """One environment, any number of score streams, no target labels."""
    first, prior, blank, obs, fault, same = data
    m, n, causes = scores.shape
    k = len(first)
    assert (
        len(prior) == k and len(same) == n and causes == 3 and np.isfinite(scores).all()
    )
    if restart is not None:
        assert onset is None and duration is None and likelihood_out is None
        assert restart.shape == (m, n) and restart.dtype == np.bool_
        assert not restart[0].any() and not scores[0].any()
    weights = np.exp(scores - scores.max(-1, keepdims=True))
    exit_rate = factors.age.hazard(factors.age.baseline(n)[1])
    if duration is not None:
        assert duration.shape == (m, n) and np.all((0 <= duration) & (duration <= 1))
    fixed = np.broadcast_to(0.75 * first, (m, k)).copy()
    waiting = np.broadcast_to(0.25 * first, (m, k)).copy()
    if onset is not None:
        assert onset.shape == (m, n - 1, 2) and np.all(onset >= 0)
        assert np.all(onset.sum(-1) <= 1 + 1e-12)
        # Waiting includes the possibility of never changing in this horizon.
        fixed[:] = 0
        waiting[:] = first
    if likelihood_out is not None:
        assert likelihood_out.shape == (m, n) and not scores.any()
    if observation_out is not None:
        assert observation_out.shape == (m, n) and observation_out.dtype == np.float64
    temporary = np.zeros((n, k))
    active = np.zeros((m, 2, n, k))
    before = np.empty((m, n, 3, 2))
    evidence = np.empty_like(before)
    post = np.empty_like(before)
    for t in range(n):
        # At time t, entries 0:t are episodes born after steps 0:t.
        if restart is not None:
            # Stream zero has processed all observations without learned scores.
            # The temporary rule distribution itself is shared across streams.
            mask = restart[:, t]
            fixed[mask] = fixed[0]
            waiting[mask] = waiting[0]
            active[mask, :, :t] = active[0, :, :t]
        live = active[:, :, :t]
        change, broken = live[:, 0], live[:, 1]
        temp = temporary[:t]
        normal = fixed + waiting
        before[:, t, 0] = normal @ blank[t]
        before[:, t, 1] = change.sum(-1) @ (temp @ blank[t])
        before[:, t, 2] = broken.sum(1) @ blank[t]
        pred = temp @ obs[t]
        likelihood = pred.sum(-1)
        live *= likelihood[None, None, :, None]
        # Fault branch conditions the retained A. Other branches use B or A alone.
        part = evidence[:, t]
        part[:, 0] = (normal @ obs[t]) * same[t]
        mixed = np.divide(
            pred,
            likelihood[:, None],
            out=np.zeros_like(pred),
            where=likelihood[:, None] > 0,
        )
        part[:, 1] = (change.sum(-1) @ mixed) * same[t]
        part[:, 2] = broken.sum(1) @ fault[t]
        raw = part * weights[:, t, :, None]
        mass = raw.sum((1, 2))
        assert (mass > 0).all()
        if likelihood_out is not None:
            likelihood_out[:, t] = mass
        post[:, t] = raw / mass[:, None, None]
        # Predictive likelihood before the current discriminative update.
        evidence_mass = part.sum((1, 2))
        if observation_out is not None:
            observation_out[:, t] = evidence_mass
        part /= evidence_mass[:, None, None]
        likelihood_a = obs[t].sum(-1)
        update = likelihood_a[None, :] * (same[t] * weights[:, t, 0] / mass)[:, None]
        fixed *= update
        waiting *= update
        change *= (same[t] * weights[:, t, 1] / mass)[:, None, None]
        broken *= (
            fault[t].sum(-1)[None, None, :] * (weights[:, t, 2] / mass)[:, None, None]
        )
        temp *= likelihood_a
        np.divide(temp, likelihood[:, None], out=temp, where=likelihood[:, None] > 0)
        end = exit_rate[None, :t][:, ::-1]
        if duration is not None:
            end = duration[:, :t][:, ::-1]
        fixed += (live.sum(1) * end[..., None]).sum(1)
        live *= 1 - end[:, None, :, None]
        if onset is None:
            active[:, :, t] = waiting[:, None, :] / 64
            waiting *= 31 / 32
        elif t < n - 1:
            active[:, :, t] = waiting[:, None, :] * onset[:, t, :, None]
            waiting *= np.maximum(0, 1 - onset[:, t].sum(-1, keepdims=True))
        temporary[t] = prior
    return before, evidence, post


def replay(data, scores):
    assert scores.shape[1:] == (32, 64, 3)
    records = [
        kernel(row, scores[:, g]) for g, row in enumerate(zip(*data, strict=True))
    ]
    return tuple(np.stack(v, axis=1) for v in zip(*records, strict=True))


def check(folder):
    original = b.fresh.read(aligned.controls.bundle)
    assert aligned.trial.digest(original) == aligned.INPUT
    meta = {}
    for entry in original["sets"]:
        v = entry["version"]
        data = factors.load(folder, v)
        before, local, posterior = replay(data, np.zeros((1, 32, 64, 3)))
        gap = {}
        for name, x, key in (
            ("before", before, "before"),
            ("joint", local, "x"),
            ("posterior", posterior, "x"),
        ):
            gap[name] = float(abs(x[0] - np.asarray(entry[key])).max())
            assert gap[name] <= 1e-10, (v, name, gap)
        meta[str(v)] = {"factors": factors.digest(data), "errors": gap}
        print(v, max(gap.values()), flush=True)
    return {
        "run": 1100,
        "inputs": aligned.INPUT,
        "newTargets": 0,
        "train": 8192,
        "held": 24576,
        "versions": meta,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, required=True)
    args = parser.parse_args()
    result = check(args.folder)
    if not PATH.exists():
        with PATH.open("x") as stream:
            json.dump(result, stream, sort_keys=True, indent=2)
            stream.write("\n")
    assert result == json.loads(PATH.read_bytes())
