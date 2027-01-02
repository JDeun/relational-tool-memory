"""Four passes over the same 256 post-encoding requests on a single backbone."""

from math import fsum

import numpy as np
from rtm_repair_memodayprofile_data import schedule
from rtm_repair_memodayprofile_verify import _integers, _percentile

ARMS = (0, 7, 1, 12)


def _inputs(raw, pred, target):
    panel = _integers(pred, (13, 256, 32, 4), 8)
    truth = _integers(target, (256, 32, 4), 8)
    responses = _integers(raw["timedPred"], (128, 4, 8), 8)
    order = _integers(raw["order"], (256,), 128)
    plan = _integers(raw["plan"], (128, 4), 4)
    if panel.dtype != np.int64 or truth.dtype != np.int64:
        raise ValueError("Expected int64 dates in the frozen panel and target")
    rng = np.random.default_rng(865704)
    if not np.array_equal(order, rng.permutation(np.arange(256) % 128)):
        raise ValueError("Unexpected account and state assignment")
    if not np.array_equal(plan, schedule(rng, 128)):
        raise ValueError("Unexpected reader rotation")
    time = np.asarray(raw["time"])
    if (
        time.shape != (128, 4, 4)
        or time.dtype != np.float64
        or not np.isfinite(time).all()
        or (time < 0).any()
        or (time[..., 0] == 0).any()
        or (time[..., 2] > time[..., 3]).any()
        or (time[..., 2:] != np.floor(time[..., 2:])).any()
    ):
        raise ValueError("Malformed timing or CUDA allocation trace")
    return panel, truth, responses, order, time


def summarize(raw, pred, target):
    """Count frozen hits once and require every timed replay to agree with them."""
    panel, truth, responses, order, time = _inputs(raw, pred, target)
    ids = np.arange(256)
    account, state = np.divmod(order, 4)
    chosen = panel[np.asarray(ARMS)[:, None], ids, account, state]
    hits = (chosen == truth[ids, account, state]).sum(axis=1)
    actual = responses.transpose(1, 0, 2).reshape(4, 4, 256)
    mismatch = np.count_nonzero(actual != chosen[:, None], axis=(1, 2))
    wall, cpu, inc, peak = np.moveaxis(time, -1, 0)
    passes = wall.reshape(4, 32, 4).sum(axis=1)
    total = passes.mean(axis=0)
    return {
        "hits": hits,
        "mismatch": mismatch,
        "wallMs": total,
        "passMs": passes,
        "batchMs": np.percentile(wall, (50, 95), axis=0).T,
        "cpuMs": cpu.mean(axis=0) / 8,
        "peakMiB": peak.max(axis=0) / 2**20,
        "incrementMiB": inc.max(axis=0) / 2**20,
        "correctPerSecond": hits * 1000 / total,
        "valid": np.asarray(not mismatch.any()),
    }


def recount(raw, pred, target):
    """Recover the same statistics by iterating the recorded execution order."""
    panel, truth, responses, order, time = _inputs(raw, pred, target)
    reference = panel.reshape(13, 256, 128)
    dates = truth.reshape(256, 128)
    hits = np.zeros(4, dtype=np.int64)
    mismatch = np.zeros_like(hits)
    for b, arms in enumerate(raw["plan"]):
        for arm in arms:
            for slot, actual in enumerate(responses[b, arm]):
                i = (8 * b + slot) % 256
                expected = reference[ARMS[arm], i, order[i]]
                mismatch[arm] += actual != expected
                if b < 32:
                    hits[arm] += expected == dates[i, order[i]]
    wall = time[:, :, 0]
    passes = np.array([[fsum(row) for row in block.T] for block in np.split(wall, 4)])
    total = np.array([fsum(row) for row in wall.T]) / 4
    per_request = np.array([fsum(x) for x in time[:, :, 1].T]) / 1024
    return {
        "hits": hits,
        "mismatch": mismatch,
        "wallMs": total,
        "passMs": passes,
        "batchMs": np.column_stack((_percentile(wall, 0.5), _percentile(wall, 0.95))),
        "cpuMs": per_request,
        "peakMiB": np.array([max(row) for row in time[:, :, 3].T]) / 1048576,
        "incrementMiB": np.array([max(row) for row in time[:, :, 2].T]) / 1048576,
        "correctPerSecond": hits / (total / 1000),
        "valid": np.asarray(mismatch.sum() == 0),
    }
