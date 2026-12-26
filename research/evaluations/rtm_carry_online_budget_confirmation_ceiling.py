"""R5475. A hindsight ceiling for one change per history, with fixed checks."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_confirmation_replay as replay
import torch

m, score = replay.m, replay.score
BASE = 18
CAPS = (0, 1, 2, 4, 8, 16, 32)
SETS = {
    "split": (0,),
    "matched": (15,),
    "internal": (0, 15, 8),
    "direct": (3, 18, 12),
    "off": (1, 16, 9),
}


def oracle(v, columns, cap):
    # One row per history. The identity of a replacement is fixed across requests.
    if v.shape != (32, 64, 26) or not np.isfinite(v).all() or not 0 <= cap <= 32:
        raise ValueError("Invalid cohort")
    means = v.mean(1)
    indices = np.array([BASE, *columns])
    best = indices[np.argmax(means[:, indices], axis=1)]
    gap = means[np.arange(32), best] - means[:, BASE]
    rank = np.argsort(-gap, kind="stable")
    pick = np.full(32, BASE)
    pick[rank[:cap]] = best[rank[:cap]]
    expected = means[:, BASE].mean() + np.sort(gap)[::-1][:cap].sum() / 32
    actual = v[np.arange(32), :, pick]
    assert np.count_nonzero(pick != BASE) <= cap
    np.testing.assert_allclose(actual.mean(), expected, atol=1e-13, rtol=0)
    return actual, pick


def panel(gain, masks):
    if gain.shape != (2, 2, 2, 256, 64, 26) or not np.isfinite(gain).all():
        raise ValueError("Expected R5264 gain tensor")
    shape = (2, 2, 2, 2, len(SETS), len(CAPS))
    changes = np.zeros(shape, int)
    counts = np.zeros((2, len(score.WINDOWS)))
    sums = np.zeros((*shape, len(score.WINDOWS)))
    winners = np.empty((*shape, 4, 32), np.uint8)
    for e in range(2):
        sl = slice(e * 128, (e + 1) * 128)
        windows = np.stack([masks[key][sl] for key in score.WINDOWS]).astype(float)
        counts[e] = windows.sum((1, 2))
        for t, u, j in np.ndindex(2, 2, 2):
            blocks = gain[t, u, j, sl].reshape(4, 32, 64, 26)
            for z, columns in enumerate(SETS.values()):
                for c, cap in enumerate(CAPS):
                    index = (e, t, u, j, z, c)
                    rows, picks = zip(
                        *(oracle(v, columns, cap) for v in blocks), strict=True
                    )
                    winners[index] = np.stack(picks)
                    changes[index] = np.count_nonzero(winners[index] != BASE)
                    sums[index] = np.einsum("whq,hq->w", windows, np.concatenate(rows))
    assert not changes[..., 0].any()
    assert (np.diff(sums[..., 0], axis=-1) >= -1e-12).all()
    return sums, counts, changes, winners


def combine(items):
    if len(items) != 4:
        raise ValueError("Missing panel")
    sums, counts, changes, winners = map(np.stack, zip(*items, strict=True))
    v = sums.sum(0) / counts.sum(0)[:, None, None, None, None, None, :]
    average = v[..., 0].mean((0, 1, 2))
    selected = changes.sum((0, 1, 2, 3))
    assert (selected <= 128 * np.array(CAPS)).all()
    harm = (v[..., 1:] < -1e-12).sum((0, 1, 2, 6))
    return {
        "means": average.tolist(),
        "harm": harm.tolist(),
        "changes": selected.tolist(),
        "guards": v.tolist(),
        "winners": sha256(winners.tobytes()).hexdigest(),
        "counts": counts.sum(0).tolist(),
        "panelSums": sums.tolist(),
    }


REG = "01113675f447af8c2841501701ff646e52c4499b"
DEST = m.ROOT / "rtm-autoresearch-5475-history-ceiling.json"


def run(folder):
    output = []
    locks = []
    reduce = score.reduce_panel

    def capture(conditional, labels, masks):
        result = reduce(conditional, labels, masks)
        gain = np.where(
            labels[None, None, None, :, :, None],
            conditional[..., 1],
            conditional[..., 0],
        )
        locks.append(sha256(gain.tobytes()).hexdigest())
        if folder is not None:
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / f"old-panel-{len(output)}.npz"
            if path.exists():
                with np.load(path) as prev:
                    np.testing.assert_array_equal(prev["gain"], gain)
                    for key in masks:
                        np.testing.assert_array_equal(prev[key], masks[key])
            else:
                with path.open("xb") as fp:
                    np.savez_compressed(fp, gain=gain, **masks)
        output.append(panel(gain, masks))
        return result

    with patch.object(score, "reduce_panel", capture):
        replay.run([0, 1, 2, 3])
    result = combine(output)
    old = m.ROOT / "rtm-autoresearch-5471-confirmation-replay.json"
    past = json.loads(old.read_text())
    for j, mu in enumerate(past["means"]):
        np.testing.assert_allclose(
            np.array(result["means"])[j, :, 0], mu[BASE], atol=1e-12, rtol=0
        )
        np.testing.assert_array_equal(
            np.array(result["harm"])[j, :, 0], past["harms"][j][BASE]
        )
    return {
        "run": 5475,
        "registration": REG,
        "historical": 5264,
        "replay": m.f.pred.sha(old),
        "candidates": SETS,
        "setOrder": list(SETS),
        "methods": m.NAMES,
        "baseline": BASE,
        "arms": m.ARMS,
        "windows": score.WINDOWS,
        "caps": CAPS,
        "target": score.TARGET,
        "axes": {
            "means": "backbone set cap",
            "changes": "backbone set cap",
            "harm": "backbone set cap",
            "guards": "environment schedule error backbone set cap window",
            "panelSums": "panel environment schedule error backbone set cap window",
        },
        "gainHashes": locks,
        **result,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--cache", type=Path)
    torch.set_num_threads(1)
    doc = run(parser.parse_args().cache)
    if not DEST.exists():
        with DEST.open("x") as fp:
            print(json.dumps(doc, indent=2, sort_keys=True, allow_nan=False), file=fp)
    assert json.loads(DEST.read_text()) == json.loads(json.dumps(doc))
    print(DEST.name, m.f.pred.sha(DEST), flush=True)
