"""R1615. Outer bounds for signed write mixtures under different selection budgets."""

import argparse
from pathlib import Path

import numpy as np
import rtm_carry_entry_score as previous
import torch

trial, b = previous.study, previous.b
split, decay, timed = trial.split, trial.decay, trial.timed
MODES = ("entry", "high", "all")
PATH = trial.trial.internal.root / "rtm-autoresearch-1615-envelope.npz"


def mass(cells, v):
    none, live = cells
    n = len(none)
    s = v.reshape(-1, n, 2, n)
    z = np.pad(s.cumsum(-1), ((0, 0), (0, 0), (0, 0), (1, 0)))
    assert abs(z).max() < 300
    left = np.exp(-z[..., :-1]).transpose(1, 2, 0, 3)
    right = np.exp(z[..., 1:]).transpose(1, 2, 0, 3)
    by_end = (left @ live.reshape(n, 2, n, 2 * n)).reshape(n, 2, len(s), n, 2)
    values = np.einsum("tcajy,tcaj->aty", by_end, right) + none
    return values.reshape(*v.shape[:-3], n, 2)


def envelope(cells, s, allowed, weights, u, v):
    # Vary each cause independently. All weights are nonnegative.
    assert weights.min() >= 0 and not np.triu(weights, 1).any()
    diff = (s[..., 1:] - s[..., :1]).transpose(0, 2, 1)
    bound = np.maximum(abs(diff[2:]), abs(diff[:2]).max(0))
    limit = np.stack((-bound, bound))
    delta = np.where(allowed[None, None, :, None, :], limit[:, :, None], diff[0])
    writes = delta[..., None, :, :] * weights[:, None, :]
    low, high = mass(cells, writes)
    assert (low <= high + 1e-12).all() and low.min() >= 0
    lo = low[..., 1] / (low[..., 1] + high[..., 0])
    hi = high[..., 1] / (high[..., 1] + low[..., 0])
    interval = u[..., None] + (v - u)[..., None] * np.stack((lo, hi), -1)
    return np.sort(interval, axis=-1)


def check(bounds, p):
    assert (bounds[..., 0] <= p + 1e-12).all()
    assert (bounds[..., 1] >= p - 1e-12).all()


def prepare(folder):
    assert b.decoder.sha256_file(trial.PATH) == previous.LOCK
    with np.load(trial.PATH, allow_pickle=False) as f:
        entry = f["entry"]
        original = dict(zip(trial.NAMES, f["forecasts"][0], strict=True))
    chosen = b.fresh.read(trial.trial.PATH)
    assert trial.trial.timing.digest(chosen) == split.earlier.LOCK
    high = np.asarray(chosen["selected"])
    np.testing.assert_array_equal(entry, trial.prior.flags(high)[0]["enter"])
    support = np.stack((entry, high, np.ones_like(entry))).reshape(3, 384, 64)
    old = b.fresh.read(decay.PATH)
    assert trial.trial.timing.digest(old) == trial.trial.earlier.LOCK
    source = b.fresh.read(decay.activity.source.study.PATH)
    assert trial.trial.timing.digest(source) == decay.activity.source.LOCK
    _, _, _, signals, _, hashes = split.review.trial.raw.inputs()
    assert hashes == old["proofs"]
    ratio = timed.ratios(timed.inputs()[0])
    values = np.asarray(source["predictions"]).reshape(384, 64, 5)
    s = np.stack([signals[m] for m in trial.READERS]).reshape(5, 384, 64, 3)
    result = np.empty((3, 3, 384, 64, 2))
    for g, row in enumerate(timed.timing.prior.records(folder, 4, 16)):
        none, paths, _ = split.review.spans(row)
        idle, live, _ = timed.adjust(none, paths, ratio)
        cells = decay.activity.indicator(idle, live)
        w = decay.retention(np.asarray(old["distance"][g]), old["mean"])[0]
        result[:, :, g] = envelope(
            cells, s[:, g], support[:, g], w, values[g, :, 1], values[g, :, 4]
        )
    assert g == 383 and result.min() >= -1e-12 and result.max() <= 1 + 1e-12
    result = result.reshape(3, 3, *entry.shape, 2)
    for i, m in enumerate(split.MODELS):
        a, c, d = result[i]
        for key in ("bilinear", "linear", "-bilinear", "-linear", "zero", m, "-" + m):
            check(a, original[key])
        for name in ("selected", "zero", "linear"):
            check(c, np.array(chosen["models"][m]["outputs"][name]))
        check(d, np.array(chosen["models"][m]["outputs"]["always"]))
        for end in (0, 1):
            check(c, a[..., end])
            check(d, c[..., end])
    return {
        "bounds": result,
        "models": np.array(split.MODELS),
        "modes": np.array(MODES),
        "parent": np.array(previous.LOCK),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, required=True)
    torch.set_num_threads(1)
    result = prepare(parser.parse_args().folder)
    if not PATH.exists():
        with PATH.open("xb") as f:
            np.savez_compressed(f, **result)
    with np.load(PATH, allow_pickle=False) as data:
        for k, v in result.items():
            np.testing.assert_array_equal(data[k], v)
    print(b.decoder.sha256_file(PATH))
