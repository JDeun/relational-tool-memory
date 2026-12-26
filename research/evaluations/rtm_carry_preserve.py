"""R1585. Redistribute cause mass within each possible observed interval."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_carry_onset as timed
import torch

b, root, review = timed.b, timed.root, timed.review
PATH = root / "rtm-autoresearch-1585-preserve.json.gz"
NAMES = ("review", "ongoing", "ended", "full", "current")


def redistribute(a, b, z):
    # Shift the first cause mass by exactly as much as the second loses.
    assert (a > 0).all() and (b > 0).all()
    assert not z.size or abs(z).max() < 300
    multiplier = np.exp(z)
    denom = a * multiplier + b
    move = (a / denom) * b * np.expm1(z)
    assert (a + move >= -1e-12).all() and (b - move >= -1e-12).all()
    assert np.allclose((a + move) + (b - move), a + b, atol=1e-12, rtol=0)
    return move


def prepare_spans(idle, live):
    masses = live.sum(-1)
    t, i, j = np.nonzero((masses[:, 0] > 0) & (masses[:, 1] > 0))
    assert ((i <= j) & (j <= t)).all()
    a, b = masses[t, 0, i, j], masses[t, 1, i, j]
    difference = live[t, 0, i, j, 1] / a - live[t, 1, i, j, 1] / b
    baseline = idle[:, 1] + live[..., 1].sum((1, 2, 3))
    return baseline, (t, i, j, a, b, difference)


def adjust(parts, scores):
    base, (t, i, j, a, b, difference) = parts
    n = len(base)
    assert scores.shape[-3:] == (n, 2, n)
    contrast = scores[..., 0, :] - scores[..., 1, :]
    prefix = np.pad(contrast.cumsum(-1), ((0, 0), (0, 0), (1, 0)))
    z = prefix[:, t, j + 1] - prefix[:, t, i]
    change = redistribute(a, b, z) * difference
    total = np.stack([np.bincount(t, weights=v, minlength=n) for v in change])
    on = t == j
    ongoing = np.stack([np.bincount(t[on], weights=v[on], minlength=n) for v in change])
    return np.stack([base + total, base + ongoing, base + total - ongoing], axis=1)


def evaluate(row, s, weights, verify=True):
    none, paths, old = review.spans(row)
    idle, live, p = timed.adjust(none, paths, weights)
    parts = prepare_spans(idle, live)
    scores, _ = timed.policies(s, p, old)
    review_scores = scores[:, 0]
    primary = adjust(parts, review_scores)
    full = adjust(parts, scores[:, 3])[:, 0]
    current = adjust(parts, scores[:, 2])[:, 0]
    predictions = np.concatenate([primary, full[:, None], current[:, None]], axis=1)
    affected = np.zeros(len(s), int)
    if verify:
        alt = s.copy()
        alt[:, 31] = 0
        undo = adjust(parts, review.policy(p, alt)[0][:, 0])
        alt[:, 31] = s[:, 31]
        restored = adjust(parts, review.policy(p, alt)[0][:, 0])
        np.testing.assert_array_equal(primary, restored)
        np.testing.assert_array_equal(primary[:, :, :31], undo[:, :, :31])
        affected = (abs(primary[:, 0] - undo[:, 0]) > 1e-12).sum(-1)
    np.testing.assert_allclose(
        primary[:, 0], primary[:, 1] + primary[:, 2] - parts[0], rtol=0, atol=1e-12
    )
    return predictions, parts[0], affected


def prepare(folder):
    data, manifest, _, signals, _, hashes = review.trial.raw.inputs()
    mix, base = timed.inputs()
    weights = timed.ratios(mix)
    s = np.stack(list(signals.values())).reshape(len(signals), 12, 32, 64, 3)
    out = np.empty((*s.shape[:-2], len(NAMES), 64))
    blank = np.empty((12, 32, 64))
    changed = np.zeros(len(signals), dtype=int)
    start = perf_counter()
    for i, entry in enumerate(data["sets"][4:]):
        v = entry["version"]
        factors = timed.timing.state.factors.load(folder, v)
        assert (
            timed.timing.state.factors.digest(factors)
            == manifest["versions"][str(v)]["factors"]
        )
        for g, row in enumerate(zip(*factors, strict=True)):
            out[:, i, g], blank[i, g], affected = evaluate(row, s[:, i, g], weights)
            changed += affected
        print(v, perf_counter() - start, flush=True)
    err = float(abs(blank.reshape(base.shape) - base).max())
    assert err < 1e-12 and changed.min() > 0 and 0 <= out.min() <= out.max() <= 1
    models = {
        m: {
            "affected": int(changed[j]),
            "predictions": {
                name: out[j, :, :, h].reshape(base.shape).tolist()
                for h, name in enumerate(NAMES)
            },
        }
        for j, m in enumerate(signals)
    }
    return {
        "run": 1585,
        "models": models,
        "proofs": hashes,
        "timing": timed.timing.TIMING,
        "removedError": err,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, required=True)
    torch.set_num_threads(1)
    assert not PATH.exists()
    doc = prepare(parser.parse_args().folder)
    b.fresh.write(PATH, doc)
    assert b.fresh.read(PATH) == doc
    print(
        review.prior.digest(doc),
        doc["removedError"],
        {m: d["affected"] for m, d in doc["models"].items()},
    )
