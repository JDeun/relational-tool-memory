"""Independent pre-outcome verification of clock, routing and reader inputs for R4119."""

import argparse
import json

import numpy as np
import rtm_carry_online_budget_frozen_forecasts as forecast
import torch

pred = forecast.pred
sha = forecast.sha


def same_prefix(flips, bits):
    prefix = flips & ((1 << np.asarray(bits)[:, None]) - 1)
    return np.where(np.triu(prefix[:, :, None] == prefix[:, None, :], 1))


def budget(error):
    # Enumerate unordered history pairs and all path pairs. Accumulate separately
    # on the winning side, with exactly half the pair mass on either side of a tie.
    prior = forecast.old.joint.data.a.W
    assert np.shape(prior) == (9,) and min(prior) >= 0 and abs(sum(prior) - 1) < 1e-14
    reference = forecast.old.allocation(error)
    a, b = np.triu_indices(32, 1)
    path = np.outer(prior, prior)
    result = np.zeros_like(reference)
    for t in range(2):
        for start in range(0, 256, 32):
            left = error[t, start + a, :, None]
            right = error[t, start + b, None, :]
            piece = ((left > right) + 0.5 * (left == right)) * path
            np.testing.assert_allclose(
                piece.sum((1, 2)) + (path - piece).sum((1, 2)), 1, rtol=0, atol=1e-14
            )
            np.add.at(result[t], start + a, piece.sum(-1) / 31)
            np.add.at(result[t], start + b, (path - piece).sum(-2) / 31)
    np.testing.assert_allclose(result.reshape(2, 8, -1).sum(-1), 16, rtol=0, atol=1e-12)
    diff = float(abs(reference - result).max())
    assert diff < 1e-14
    return diff


def writes(doc, features, index, time, which):
    steps = doc["steps"][which]
    observed = (steps <= time[:, None]).sum(1)
    h, i, j = same_prefix(doc["flips"][which], observed)
    if not len(h):
        return {"pairs": 0, "raw": 0.0, "reader": 0.0}
    left = index[:, h, i]
    right = index[:, h, j]
    x = features["x"]
    y = np.moveaxis(features["scores"], 3, 0)
    raw = float(abs(x[left] - x[right]).max())
    reader = float(abs(y[left] - y[right]).max())
    assert raw < 1e-10 and reader < 1e-8
    return {"pairs": len(h), "raw": raw, "reader": reader}


def audit(i):
    with np.load(pred.inputs.path(i)) as f, np.load(pred.output(i)) as z:
        d = {k: f[k] for k in ("steps", "flips")}
        feat = {
            k: z[k] for k in ("initial_index", "refresh_index", "x", "scores", "use")
        }
        assert str(z["input"]) == sha(pred.inputs.path(i))
        error = z["grid"][..., 5, 0]
        stop, first = z["stop"], z["first"]
    h, i1, i2 = same_prefix(d["flips"], np.full(256, 6))
    assert len(h) > 0
    np.testing.assert_array_equal(error[:, h, i1], error[:, h, i2])
    six = len(h)
    # Earlier stopping and first review selection must already agree at the stop.
    for t in range(2):
        for k in range(4):
            h, i1, i2 = same_prefix(d["flips"], np.full(256, k + 1))
            mask = (stop[t, h, i1] <= k) | (stop[t, h, i2] <= k)
            a, b, c = [x[mask] for x in (h, i1, i2)]
            for field in (stop, first):
                np.testing.assert_array_equal(field[t, a, b], field[t, a, c])
    due = d["steps"][:, 5] + 2
    after = d["steps"][:, 6]
    use = feat["use"]
    np.testing.assert_array_equal(after > due, use)
    initial = writes(
        d, feat, feat["initial_index"].reshape(2, 256, 9), due, slice(None)
    )
    refresh = writes(d, feat, feat["refresh_index"].reshape(2, -1, 9), after[use], use)
    return {
        "trial": 4109 + i,
        "input": sha(pred.inputs.path(i)),
        "reader": sha(pred.output(i)),
        "sixthPairs": six,
        "initial": initial,
        "refresh": refresh,
        "assigned": budget(error),
        "laterHistories": int(use.sum()),
    }


def report(count):
    return {
        "panels": [audit(i) for i in range(count)],
        "orderedSchedules": forecast.SCHEDULES,
        "historyPairsPerBlock": 496,
        "pathPairsPerPair": 81,
        "blocksPerPanel": 8,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--panels", type=int, choices=range(1, 5), default=4)
    print(
        json.dumps(
            report(parser.parse_args().panels),
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
    )
