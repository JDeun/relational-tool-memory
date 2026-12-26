"""R1060. Exact timing and interaction accounting for observed, fixed-schedule replies."""

from math import comb

import numpy as np
import rtm_age_subsets as replay
import torch

b, score = replay.b, replay.score
SIZE = np.array([i.bit_count() for i in range(256)])


def allocate(loss):
    assert loss.ndim == 3 and loss.shape[1] == 256
    values = []
    for i in range(8):
        bit = 1 << i
        off = np.flatnonzero(np.arange(256) & bit == 0)
        weights = np.array([1 / (8 * comb(7, int(k))) for k in SIZE[off]])
        assert abs(weights.sum() - 1) < 1e-12
        values.append(
            np.einsum("ijk,j->ik", loss[:, off] - loss[:, off + bit], weights)
        )
    out = np.stack(values, 1)
    np.testing.assert_allclose(out.sum(1), loss[:, 0] - loss[:, -1], atol=1e-12, rtol=0)
    return out


def impacts(values, times):
    total = values.mean(-1)
    lag = np.arange(64) - times[..., None]
    assert not values[lag < 0].any()
    n = total.size
    bins = {"now": lag == 0, "nextFour": (lag >= 1) & (lag <= 4), "later": lag >= 5}
    sums = {k: float((values * mask).sum(1).mean()) for k, mask in bins.items()}
    all_gain = float(total.sum(1).mean())
    assert abs(sum(sums.values()) - all_gain) < 1e-12
    return {
        "sum": all_gain,
        "lag": sums,
        "perReply": float(total.mean()),
        "count": n,
        "helpful": int((total > 1e-12).sum()),
        "harmful": int((total < -1e-12).sum()),
        "neutral": int((np.abs(total) <= 1e-12).sum()),
        "byPosition": total.mean(0).tolist(),
    }


def summarize(y, p, times, phase):
    assert p.shape == (len(y), 256, 64) and times.shape == (len(y), 8)
    assert y.shape == phase.shape == (len(y), 64)
    loss = (p - y[:, None, :]) ** 2
    values = allocate(loss)
    ids = 1 << np.arange(8)
    alone = loss[:, 0:1] - loss[:, ids]
    last = loss[:, 255 - ids] - loss[:, 255:]
    delta = loss[:, 0] - loss[:, -1]
    gap = float(np.abs(values.sum(1) - delta).max())
    totals = impacts(values, times)
    gain = float(delta.mean())
    assert abs(totals["sum"] - gain) < 1e-12
    future = totals["lag"]["nextFour"] + totals["lag"]["later"]
    phase_gain = [float(delta[phase == i].mean()) for i in range(5)]
    return {
        "paths": len(y),
        "full": float(loss[:, -1].mean()),
        "off": float(loss[:, 0].mean()),
        "gain": gain,
        "byPhase": phase_gain,
        "future": future,
        "shapley": totals,
        "alone": impacts(alone, times),
        "last": impacts(last, times),
        "gap": gap,
        "byCount": [float(loss[:, SIZE == i].mean()) for i in range(9)],
        "laterMajority": bool(gain > 0 and future > gain / 2),
    }


def report():
    with np.load(replay.PATH, allow_pickle=False) as raw:
        assert str(raw["source"]) == score.SOURCE
        p, times = raw["p"], raw["steps"]
    assert p.shape == (192, 256, 64) and times.shape == (192, 8)
    for t, z, f in zip(times, p, np.concatenate(replay.refs()), strict=True):
        replay.check(t, z, f)
    panels = {}
    for k, (_, y, phase) in score.controls().items():
        if k == "pairs":
            y, phase = [x.transpose(0, 3, 1, 2, 4) for x in (y, phase)]
            sl = slice(0, 128)
        else:
            sl = slice(128, None)
        panels[k] = summarize(
            y.reshape(-1, 64), p[sl], times[sl], phase.reshape(-1, 64)
        )
    return {
        "run": 1060,
        "sha256": b.decoder.sha256_file(replay.PATH),
        "heldTargets": 12288,
        "newTargets": 0,
        "panels": panels,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report())
