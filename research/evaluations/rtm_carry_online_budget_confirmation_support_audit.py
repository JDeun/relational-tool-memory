"""R5559. Check archived verification support by summing the observation likelihoods."""

import json
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_confirmation_support as check
import torch

m = check.m
on = m.mix.on
source = m.source
REG = "f3304e81ab5b2165c7de393a4840ad8a6b6dc6b7"
LOCK = "e60731c3009dfecf21a04c02b373dddd6650a9b964a856f60055d1f0b419c9b2"
DEST = source.ROOT / "rtm-autoresearch-5559-confirmation-support-audit.json"


def select(steps):
    due = steps[:, 5] + 2
    if due.shape != (256,) or (due > 63).any():
        raise ValueError("Unexpected panel")
    picks = 32 * np.arange(8) + due.reshape(8, 32).argmin(-1)
    return np.unique(np.r_[picks, np.flatnonzero(due == 63)[:1]])


def direct(loglike, prior, first, second):
    if (
        loglike.ndim != 2
        or loglike.shape[0] != 4
        or prior.shape != first.shape
        or prior.shape != second.shape
        or loglike.shape[1] != prior.shape[1]
    ):
        raise ValueError("Misaligned true responses")
    scale = np.exp(loglike - loglike.max())
    w = prior * first
    den = scale @ w.T
    hit = scale @ (w * second).T
    miss = scale @ (w * (~second)).T
    if not ((den > 0).all() and (hit > 0).all() and (miss >= 0).all()):
        raise ValueError("Unsupported reply")
    err = float(abs((hit + miss) / den - 1).max())
    return hit / den, hit.sum(0) / den.sum(0), err


def audit(j):
    module, i = (on.evidence.held if j < 4 else on.second), j % 4
    read = check.r.pool.fixed.transfer.read if j >= 4 else source.read
    with read(f"{5247 + i}-variance-value") as val:
        probability = val["values"][0]
    obs, doc, _, _ = module.value.archive.load(i)
    selected = select(obs["steps"])
    _, L, D = m.score.read(j)
    trace, original = check.panel(j)
    panel = module.value.pred.inputs.panels.panel(i)
    results = []
    with patch.object(on.factor.panel.ref, "panel", panel):
        for h, (args, slots, bits) in enumerate(on.factor.panel.ref.rows()):
            if h not in selected:
                continue
            steps = obs["steps"][h]
            np.testing.assert_array_equal(steps, args[3])
            start = int(steps[5]) + 2
            likelihood = on.hypotheses(args, slots)[0][:, :, 0].reshape(4, -1)
            flips = obs["flips"][h]
            which = doc["first"][:, h].ravel()
            assert ((which >= 0) & (which < 4)).all()
            actual = (np.tile(flips, 2) >> 5) & 1
            verified = (np.tile(flips, 2) >> which) & 1
            counts = 1 << np.searchsorted(steps, np.arange(64), side="right")
            offsets = counts.cumsum() - counts
            errors = []
            for k in range(start, 64):
                n = counts[k]
                ids = np.arange(n)
                # Build only the received prefix, never reading unobserved answer bits.
                seen = int(np.searchsorted(steps, k, side="right"))
                response = bits[:seen] @ (1 << np.arange(seen))
                received = response ^ (np.tile(flips, 2) % n)
                err = received[:, None] ^ ids
                prior = on.factor.panel.WEIGHTS.reshape(-1, n).sum(0)[err]
                first = ((err >> which[:, None]) & 1) == verified[:, None]
                second = ((err >> 5) & 1) == actual[:, None]
                qs, q, complement = direct(
                    likelihood[:, offsets[k] + ids], prior, first, second
                )
                p = probability[:, h, :, k].ravel()
                ref = np.where(actual, p, 1 - p)
                l = L[:, :, :, h, :, k].reshape(2, 2, -1)
                d = D[:, :, h, :, k].reshape(2, -1)
                est = mix_probabilities(ref, l, d)
                log, _ = check.verify_log(ref, l, d)
                if k == start:
                    initial = np.log(q)
                increase = np.log(q) - initial
                cached = trace[:, h, :, k, 0].ravel()
                errors.append(
                    [
                        complement,
                        abs(qs - est).max(),
                        abs(np.log(q) - log).max(),
                        abs(increase - cached).max(),
                    ]
                )
            worst = np.max(errors, axis=0)
            assert worst.max() < 1e-10, worst
            results.append([int(h), start, 18 * len(errors), *worst.tolist()])
    assert [x[0] for x in results] == selected.tolist()
    return {"run": j, "checks": original, "rows": results}


def mix_probabilities(ref, l, d):
    diff = d[1] - d[0]
    return ref * np.exp(
        np.stack(
            [np.zeros_like(ref), l[0, 1] - l[0, 0], diff, diff + l[1, 1] - l[1, 0]]
        )
    )


def report():
    assert source.sha(check.DEST) == LOCK
    ref = json.loads(check.DEST.read_text())
    assert ref["source"] == check.LOCK and ref["registration"] == check.REG
    panels = []
    for j in range(8):
        x = audit(j)
        assert x["checks"] == ref["R5473" if j >= 4 else "R5264"]["checks"][j % 4]
        panels.append(x)
        print(j, len(x["rows"]), flush=True)
    rows = np.concatenate([x["rows"] for x in panels])
    return {
        "run": 5559,
        "registration": REG,
        "source": LOCK,
        "panels": panels,
        "axes": "history arrival count complement conditional logMixture support",
        "count": int(rows[:, 2].sum()),
        "histories": len(rows),
        "errors": rows[:, 3:].max(0).tolist(),
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    check.r.pool.prev.cache.write(DEST, report())
