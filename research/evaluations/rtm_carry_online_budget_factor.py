"""R3541–3544. Causal-prefix reconstruction of both posterior factorizations."""

import sys
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_alignment as alignment
import rtm_carry_online_current_second_panel as panel
import torch

seal = alignment.seal
trial = panel.mix.tree.trial
ROOT = panel.PATH.parent
RUNS = (3086, 3246, 3456)
SOURCES = (panel.panel, seal.previous.panel, seal.panel)
LOCKS = (
    "d2d286bc14017777571b185f1b176b3c18fb60086f82c6963d479b81b6bb500d",
    "3faca510590153931e08fd64dfdc532e75fa76535a46bc997933ba0bd044242a",
    "0b313c4c8c1275acd3dedb8bf8ea1e5af40c7cd9e364badf75fcd959f7476981",
)


def output(r, folder=ROOT):
    return folder / f"rtm-autoresearch-{3542 + r}-factor.npz"


# R1903 recursion, retaining disjoint posterior mass and joint positive mass.
def tree(args, slots):
    first, rule, rows, steps, hazards = args
    n = len(rows)
    assert n == 64 and len(steps) == len(slots) == 8 and np.all(np.diff(steps) > 0)
    checks = dict(zip(steps, slots, strict=True))
    waiting = first[None, :].copy()
    fixed = np.zeros_like(waiting)
    active = np.zeros((1, 0, len(first)))
    fault = active.copy()
    temporary = active.copy()
    broken = np.zeros((0, len(first)))
    log = np.zeros(1)
    end = trial.factors.age.hazard(trial.factors.age.baseline(n)[1])
    channel = np.where(trial.trial.REPLY > 0.5, 0.95, 0.05)
    outputs = []
    for t, (table, blank, point, _) in enumerate(rows):
        obs = table.numpy()
        base = blank.numpy()
        if t in checks:
            profiles = [point] + [k for k in trial.trial.POINTS if k != point]
            ch = channel[profiles[checks[t]] - 1]
            mask = np.repeat(ch, len(log), axis=0)
            # Lowest-order bit denotes the first response.
            waiting, fixed, active, fault, temporary, log = [
                np.concatenate((v, v), axis=0)
                for v in (waiting, fixed, active, fault, temporary, log)
            ]
        else:
            mask = np.ones((1, 16))
        normal = mask @ obs.T
        positive = mask[:, 1::2] @ obs[:, 1::2].T
        alt = mask @ base.T
        altpos = mask[:, 1::2] @ base[:, 1::2].T
        rel = waiting + fixed
        success = (rel * positive).sum(-1)
        total = (rel * normal).sum(-1)
        active_mass = active.sum(-1)
        cond = (temporary * normal[:, None]).sum(-1)
        total += (active_mass * cond).sum(-1)
        success += (active_mass * (temporary * positive[:, None]).sum(-1)).sum(-1)
        active *= cond[..., None]
        fault *= (broken @ obs.sum(-1))[None, :, None]
        mass = fault.sum(1)
        total += (mass * alt).sum(-1)
        success += (mass * altpos).sum(-1)
        assert (total > 0).all()
        log += np.log(total)
        parts = []
        for weight, hit in [
            ((waiting * normal).sum(-1), (waiting * positive).sum(-1)),
            (
                (active_mass * cond).sum(-1),
                (active_mass * (temporary * positive[:, None]).sum(-1)).sum(-1),
            ),
            ((mass * alt).sum(-1), (mass * altpos).sum(-1)),
            ((fixed * normal).sum(-1), (fixed * positive).sum(-1)),
        ]:
            parts.extend((weight / total, hit / total))
        outputs.append(np.stack([log, success / total, *parts]))
        if t == n - 1:
            break
        # Keep original and temporary rule distributions separate by cause.
        waiting *= normal / total[:, None]
        fixed *= normal / total[:, None]
        active /= total[:, None, None]
        fault *= (alt / total[:, None])[:, None]
        temporary *= normal[:, None]
        broken *= obs.sum(-1)
        for z in (temporary, broken):
            denom = z.sum(-1, keepdims=True)
            np.divide(z, denom, out=z, where=denom > 0)
        move = end[:t][::-1][None, :, None]
        fixed += ((active + fault) * move).sum(1)
        active *= 1 - move
        fault *= 1 - move
        active = np.concatenate((active, hazards[t, 0] * waiting[:, None]), axis=1)
        fault = np.concatenate((fault, hazards[t, 1] * waiting[:, None]), axis=1)
        waiting *= 1 - hazards[t].sum()
        temporary = np.concatenate(
            (temporary, np.broadcast_to(rule, (len(log), 1, len(first)))), axis=1
        )
        broken = np.concatenate((broken, rule[None]), axis=0)
    return np.concatenate(outputs, axis=1)


def posterior(raw, steps, received, first, answer):
    # answer holds exactly two verified error bits, never a future outcome.
    counts = 1 << np.searchsorted(steps, np.arange(64), side="right")
    starts = counts.cumsum() - counts
    result = np.zeros((2, 18, 64, 4, 2))
    which = first.ravel()
    for seen in range(6, 9):
        size = 1 << seen
        times = np.flatnonzero(counts == size)
        ids = np.arange(size)
        rows = raw[:, starts[times] + ids[:, None]]
        like = np.exp(rows[0] - rows[0].max(0))
        err = (np.tile(received, 2)[:, None] % size) ^ ids
        prior = panel.WEIGHTS.reshape(-1, size).sum(0)[err]
        w = prior * (((err >> which[:, None]) & 1) == answer[0, :, None])
        v = w * (((err >> 5) & 1) == answer[1, :, None])
        for i, z in enumerate((w, v)):
            denom = z @ like
            assert denom.min() > 0
            current = ((z @ (rows[2:] * like)) / denom).transpose(1, 2, 0)
            result[i][:, times] = current.reshape(18, -1, 4, 2)
    return result.reshape(2, 2, 9, 64, 4, 2)


def unpack(joint):
    mass, hit = np.moveaxis(joint, -1, 0)
    assert np.isfinite(joint).all() and joint.min() >= 0 and (hit <= mass + 1e-13).all()
    np.testing.assert_array_equal(mass[0] > 0, mass[1] > 0)
    cond = np.divide(hit, mass, out=np.zeros_like(hit), where=mass > 0)
    a, b = mass
    x, y = cond
    return np.stack(
        [(a * x).sum(-1), (b * y).sum(-1), (a * y).sum(-1), (b * x).sum(-1)]
    )


def collect(r, folder):
    dest = output(r, folder)
    assert not dest.exists()
    num, lock = alignment.SOURCES[r]
    source = ROOT / f"rtm-autoresearch-{num}-pool-inputs.npz"
    assert seal.sha(source) == lock
    with np.load(source) as f:
        steps, flips = f["steps"], f["flips"]
        assert str(f["source"]) == seal.sha(SOURCES[r].PATH)
    path = (panel.PATH, seal.previous.frozen.PATH, seal.frozen.PATH)[r]
    assert seal.sha(path) == LOCKS[r]
    with np.load(path) as f:
        if r == 0:
            s, z, _, _, first, one = panel.inputs()
            np.testing.assert_array_equal(s, steps)
            np.testing.assert_array_equal(z, flips)
        else:
            first, one = f["first"], f["one"]
        two = f["pairs"][..., 5, :]
    reconstruct(
        RUNS[r], SOURCES[r], lock, LOCKS[r], steps, flips, first, one, two, dest
    )


def reconstruct(n, source, lock, predictions, steps, flips, first, one, two, dest):
    assert not dest.exists()
    assert first.max() < 4 and first.min() >= 0
    start = perf_counter()
    values = []
    with patch.object(panel.ref, "panel", source):
        for i, (args, slots, bits) in enumerate(panel.ref.rows()):
            np.testing.assert_array_equal(args[3], steps[i])
            raw = tree(args, slots)
            if i % 32 == 0:
                np.testing.assert_allclose(
                    raw[:2], panel.mix.tree.tree(args, slots), atol=1e-12, rtol=0
                )
            received = int(bits @ (1 << np.arange(8))) ^ flips[i]
            answers = np.stack(
                [(np.tile(flips[i], 2) >> k) & 1 for k in (first[:, i].ravel(), 5)]
            )
            result = posterior(raw, steps[i], received, first[:, i], answers)
            arrival = steps[i, 5] + 2
            result[1, :, :, :arrival] = result[0, :, :, :arrival]
            # No pre-request states are exported or needed.
            np.testing.assert_allclose(
                result[..., 0].sum(-1),
                np.broadcast_to(np.arange(64) >= steps[i, 5], result.shape[:-2]),
                rtol=0,
                atol=1e-12,
            )
            if i % 32 == 0:
                for j in (6, 7):
                    changed = posterior(
                        raw, steps[i], received ^ (1 << j), first[:, i], answers
                    )
                    stop = steps[i, j]
                    np.testing.assert_array_equal(
                        result[0, :, :, :stop], changed[0, :, :, :stop]
                    )
                    np.testing.assert_array_equal(
                        result[1, :, :, arrival:stop], changed[1, :, :, arrival:stop]
                    )
            values.append(result)
            if (i + 1) % 32 == 0:
                print(n, i + 1, perf_counter() - start, flush=True)
    joint = np.stack(values, axis=2)
    assert joint.shape == (2, 2, 256, 9, 64, 4, 2)
    raw = unpack(joint)
    ready = np.arange(64) >= steps[:, None, 5, None]
    preds = np.where(ready, raw, one)
    error = abs(preds[:2] - np.stack([one, two])).max()
    assert error < 1e-10
    assert (
        np.max(
            abs(np.where(np.arange(64) < steps[:, None, 5, None] + 2, preds - one, 0))
        )
        < 1e-10
    )
    # Use the original exact prefix before the second reply.
    preds = np.where(np.arange(64) >= steps[:, None, 5, None] + 2, preds, one)
    seal.frozen.model.save(
        dest,
        {
            "cross": preds[2:],
            "source": np.array(lock),
            "predictions": np.array(predictions),
            "error": np.array(error),
            "trial": np.array(n),
        },
    )
    print(n, error, perf_counter() - start, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    collect(
        RUNS.index(int(sys.argv[1])), Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT
    )
