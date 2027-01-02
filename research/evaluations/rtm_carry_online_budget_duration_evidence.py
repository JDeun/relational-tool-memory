"""R5332–5339. Reconstruct causal evidence for two duration hypotheses without targets."""

import argparse
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_variance_duration as held
import rtm_carry_online_budget_wait_duration as history
import torch

REG = "2c71d5425210f1548669377e11f84c0c3fdb7c97"
LOCKS = [
    "31da8a161d7d6df04e35524f4ea7fff07d8d3d380e29399bd4e53bb90a3a7eea",
    "65b93a9e09354e20725944acb046fd30886a51d920fdb49a6732e9eb271bb9a9",
    "c609a544dca3608f1d52382ce75111e2233f40bfdbca08d56a8f38cc7dd5f152",
    "d7f502bd4a09c1f2c8dc752bc8c299333fbad61852fddb72ae493b5d45b539fa",
    "2a684984678186827dbd8fdd526008ac5b4cadaca9344b40575b5b317dc379ee",
    "5d62c1c82df9b6f8afafe9bdd14c22c5cda5d92491ddc01d0ef179ad2a9f04e0",
    "ca7cd8dfc0d560078821d9623f3e6096b0d01f8f47b18896a7c72407d5d80c5e",
    "41c3e83ad4198e2d99f0041e3a8ffbdcf6491a34c4dbe9cc827f6fc75004534e",
]
base = history.original
factor = base.factor
ROOT = history.value.ROOT


def path(run, folder=ROOT):
    if run not in range(5332, 5340):
        raise ValueError("Unknown panel")
    return folder / f"rtm-autoresearch-{run}-duration-evidence.npz"


def weight(log_ratio):
    return np.exp(-np.logaddexp(0.0, -log_ratio))


def marginal(raw, prior, first_mask, second_mask):
    # raw has two duration hypotheses, log evidence and conditional hit,
    # possible true responses, and current times. Integrate over errors once.
    log, hit = raw[:, 0], raw[:, 1]
    first = prior * first_mask
    both = first * second_mask
    w = np.stack([first, both, first * (~second_mask)])
    top = log.max(1, keepdims=True)
    mass = np.exp(log - top)
    den = w[None] @ mass[:, None]
    if (den <= 0).any() or not np.isfinite(den).all():
        raise ValueError("Impossible response history")
    np.testing.assert_allclose(den[:, 1] + den[:, 2], den[:, 0], atol=1e-14, rtol=1e-12)
    log_evidence = np.log(den[:, :2]) + top[:, None]
    ratio = log_evidence[1] - log_evidence[0]
    post = weight(ratio)
    prob = (w[None, :2] @ (mass * hit)[:, None]) / den[:, :2]
    avg = (1 - post) * prob[0] + post * prob[1]
    # Independent common offset over *both* models.
    joint = np.exp(log - log.max((0, 1), keepdims=True))
    pooled = (w[:2] @ (joint * hit).sum(0)) / (w[:2] @ joint.sum(0))
    err = max(
        float(abs(pooled - avg).max()),
        float(abs(den[:, 1] + den[:, 2] - den[:, 0]).max()),
    )
    assert err < 1e-10
    return ratio, avg, prob, err


def observe(raw, s, received, which, replies):
    counts = 1 << np.searchsorted(s, np.arange(64), side="right")
    starts = counts.cumsum() - counts
    out = np.zeros((8, 18, 64))
    err = 0.0
    for n in (64, 128, 256):
        t = np.flatnonzero((counts == n) & (np.arange(64) >= s[5] + 2))
        if not len(t):
            continue
        ids = np.arange(n)
        data = raw[:, :, starts[t] + ids[:, None]]
        errors = (np.tile(received, 2)[:, None] % n) ^ ids
        prior = factor.panel.WEIGHTS.reshape(-1, n).sum(0)[errors]
        match = ((errors >> which[:, None]) & 1) == replies[0, :, None]
        second = ((errors >> 5) & 1) == replies[1, :, None]
        ratio, avg, prob, diff = marginal(data, prior, match, second)
        err = max(err, diff)
        out[0:2, :, t] = ratio
        out[2:4, :, t] = avg
        out[4:, :, t] = prob.reshape(4, 18, -1)
    return out.reshape(8, 2, 9, 64), err


def source(run):
    i = (run - 5332) % 4
    module = history if run < 5336 else held
    assert module.value.pred.sha(module.path(i)) == LOCKS[run - 5332]
    return module, i


def compute(run):
    module, i = source(run)
    expected = module.verify(i)
    d, doc, _, _ = module.value.archive.load(i)
    src = module.value.pred.inputs.panels.panel(i)
    errors = np.zeros(3)
    records = []
    start = perf_counter()
    with patch.object(factor.panel.ref, "panel", src):
        for h, (args, slots, bits) in enumerate(factor.panel.ref.rows()):
            s = d["steps"][h]
            np.testing.assert_array_equal(s, args[3])
            flips = d["flips"][h]
            received = int(bits @ (1 << np.arange(8))) ^ flips
            which = doc["first"][:, h].ravel()
            assert which.shape == (18,) and ((which >= 0) & (which < 4)).all()
            replies = np.stack([(np.tile(flips, 2) >> j) & 1 for j in (which, 5)])
            long = factor.tree(args, slots)[:2]
            with patch.object(base.age, "baseline", base.fast):
                short = factor.tree(args, slots)[:2]
            raw = np.stack([long, short])
            packed, err = observe(raw, s, received, which, replies)
            errors[0] = max(errors[0], err)
            assert not packed[..., : s[5] + 2].any() and np.isfinite(packed).all()
            delta = abs(packed[4:].reshape(2, 2, 2, 9, 64) - expected[:, :, :, h]).max()
            errors[1] = max(errors[1], float(delta))
            for j in (6, 7):
                alt, _ = observe(raw, s, received ^ (1 << j), which, replies)
                errors[2] = max(
                    errors[2], float(abs(alt[..., : s[j]] - packed[..., : s[j]]).max())
                )
            if h == 0:
                same, _ = observe(np.stack([long, long]), s, received, which, replies)
                assert (weight(same[:2]) == 0.5).all()
            assert max(errors) < 1e-10, errors
            records.append(packed[:4])
            if h in (0, 7) or (h + 1) % 64 == 0:
                print(run, h + 1, errors, round(perf_counter() - start, 2), flush=True)
    assert len(records) == 256
    data = np.stack(records, axis=2)
    diff = abs(weight(data[0]) - weight(data[1]))
    return {
        "run": run,
        "registration": REG,
        "source": LOCKS[run - 5332],
        "logRatio": data[:2],
        "mixed": data[2:],
        "errors": errors,
        "changed": int((diff > 1e-6).sum()),
        "maximum": diff.max(),
    }


def capture(run, folder):
    dest = path(run, folder)
    if dest.exists():
        raise FileExistsError(dest)
    record = compute(run)
    with dest.open("xb") as f:
        np.savez_compressed(f, **record)
    print(
        run,
        record["changed"],
        record["maximum"],
        history.value.pred.sha(dest),
        flush=True,
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("runs", type=int, nargs="+", choices=range(5332, 5340))
    parser.add_argument("--folder", type=Path, default=ROOT)
    args = parser.parse_args()
    for run in args.runs:
        capture(run, args.folder)
