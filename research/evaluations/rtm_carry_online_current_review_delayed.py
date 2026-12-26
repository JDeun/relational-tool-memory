"""R2148. Replace one observation after two requests, comparing every reader and policy."""

import sys

import numpy as np
import rtm_carry_online_current_review_selection as select
import torch

read = select.read
inputs = read.inputs
model = select.model
PATH = select.PATH.with_name("rtm-autoresearch-2148-delayed.npz")


def path_forecasts(scores, q, stats, steps):
    # Path-major forecasts under all four readers.
    count = (steps[:, :, None] <= np.arange(64)).sum(1)
    log = q * np.tanh(scores[..., 0] - scores[..., 1])
    pad = np.pad(log, ((0, 0), (0, 0), (1, 0)))
    shift = np.expm1(np.take_along_axis(pad, count[None], axis=-1))
    m, h, p = np.moveaxis(stats, -1, 0)
    forecasts = (p + shift * h) / (1 + shift * m)
    assert (
        np.isfinite(forecasts).all()
        and forecasts.min() >= -1e-12
        and forecasts.max() <= 1 + 1e-12
    )
    np.testing.assert_allclose(forecasts[-1], p, rtol=0, atol=1e-12)
    return forecasts


def plan(choices, steps, flips):
    # All shapes are policy x history x delivery. -1 never requests review.
    called = choices >= 0
    pos = np.maximum(choices, 0)
    start = steps[np.arange(len(steps))[:, None], pos]
    start = np.where(called, start, 64)
    wrong = called & (((flips >> pos) & 1) == 1)
    effective = wrong & (start + 2 < 64)
    arrived = np.where(effective, start + 2, 64)
    repaired = np.where(effective, flips & ~(1 << pos), flips)
    return start, arrived, repaired


def apply(pred, idx, choices, steps, flips):
    start, arrived, repaired = plan(choices, steps, flips)
    way = np.take_along_axis(idx[None], (choices + 1)[..., None], axis=-1)[..., 0]
    original = pred[:, idx[..., 0]]
    active = arrived[..., None] <= np.arange(64)
    out = np.where(active[None], pred[:, way], original[:, None])
    assert (np.where(active[None], 0.0, out - original[:, None]) == 0.0).all()
    assert ((repaired == flips) == (arrived == 64)).all()
    return {"forecast": out, "start": start, "arrived": arrived, "repaired": repaired}


def mapping(idx, steps, flips, n):
    keys = np.empty((n, 2), int)
    count = 0
    for i, masks in enumerate(flips):
        ids = inputs.keys(masks, True)
        lut = {k: count + j for j, k in enumerate(ids)}
        for j, m in enumerate(masks):
            assert idx[i, j, 0] == lut[int(m)]
            assert list(idx[i, j, 1:]) == [lut[int(m) & ~(1 << k)] for k in range(8)]
        keys[count : count + len(ids)] = [(i, k) for k in ids]
        count += len(ids)
    assert count == n
    return steps[keys[:, 0]], keys


def prepare(lock):
    assert model.sha(select.PATH) == lock
    with np.load(select.PATH) as f:
        frozen = select.prepare(str(f["source"]))
        assert set(f.files) == set(frozen)
        for k, v in frozen.items():
            np.testing.assert_array_equal(f[k], v)
        choices = f["choices"]
    with np.load(read.PATH) as f, np.load(inputs.PATH) as g:
        s = f["test_scores"]
        idx, steps, flips, q, stats = (
            g["test_" + k] for k in ("idx", "steps", "flips", "q", "stats")
        )
        times, keys = mapping(idx, steps, flips, len(q))
        pred = path_forecasts(s, q, stats, times)
    result = apply(pred, idx, choices, steps, flips)
    # Every prefix and its final actions are determined by the responses to date.
    audit = inputs.twin.prior.prefix.audit
    for v in result["forecast"].transpose(1, 2, 3, 4, 0):
        assert audit(v, steps, flips)[1] < 1e-10
    assert np.array_equal(result["forecast"][:, -1], pred[:, idx[..., 0]])
    return {
        "source": np.array(lock),
        "readers": np.array(read.NAMES),
        "policies": np.array(select.POLICIES),
        "choices": choices,
        "keys": keys,
        "steps": steps,
        "flips": flips,
        **result,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    model.save(PATH, prepare(sys.argv[1]))
