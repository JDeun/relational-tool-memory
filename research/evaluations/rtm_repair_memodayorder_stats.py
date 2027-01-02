"""Phase costs and arrival-order deadlines under three different reuse schedules."""

from math import fsum

import numpy as np
from rtm_repair_memodayorder_plan import canonical

_SHAPE = (6, 3)
_ARRIVAL_NS = 100_000_000
_DEADLINE_NS = 500_000_000


def _inputs(raw, expected, target, visits):
    pred, expected, target = map(np.asarray, (raw["pred"], expected, target))
    for days, shape in (
        (pred, (*_SHAPE, 128, 8)),
        (expected, (6, 4, 256)),
        (target, (4, 256)),
    ):
        if (
            days.shape != shape
            or days.dtype != np.int64
            or ((days < 0) | (days > 7)).any()
        ):
            raise ValueError("Expected int64 delivery day codes in [0, 7]")
    wall, cpu, energy = (np.asarray(raw[k]) for k in ("wallMs", "cpuMs", "energyJ"))
    if (
        wall.shape != (*_SHAPE, 128)
        or cpu.shape != wall.shape
        or energy.shape != _SHAPE
        or any(
            x.dtype != np.float64 or not np.isfinite(x).all()
            for x in (wall, cpu, energy)
        )
        or (wall < 1e-6).any()
        or (wall > np.iinfo(np.int64).max // 129 / 1e6).any()
        or (cpu < 0).any()
        or ((energy < 0) & (energy != -1)).any()
    ):
        raise ValueError("Expected valid measured wall, CPU and GPU energy fields")
    visits = np.asarray(visits)
    if visits.shape != (3, 128, 2) or visits.dtype != np.int64:
        raise ValueError("Expected three phase and block schedules in int64")
    return pred, expected, target, wall, cpu, energy, visits


def summarize(raw, expected, target, visits):
    """Aggregate four passes and simulate one queue without resetting between passes."""
    pred, expected, target, wall, cpu, energy, visits = _inputs(
        raw, expected, target, visits
    )
    # Find the arrival index for each canonical visit. Keep service times in
    # arrival order until the entire queue simulation is complete.
    ids = np.broadcast_to(np.arange(128)[None, :, None], (3, 128, 1))
    index = canonical(ids, visits)[None, ..., 0]
    answers = np.take_along_axis(pred, index[..., None], axis=2).reshape(
        *_SHAPE, 4, 256
    )
    correct = answers == target
    pass_hits = correct.sum(axis=-1)
    hits = pass_hits.sum(axis=-1)
    elapsed = wall.sum(axis=-1)

    # Restore the monotonic clock's integer resolution before testing deadlines.
    # The largest positive arrival-minus-work gap so far is cumulative idle time.
    service = np.rint(wall * 1e6).astype(np.int64)
    arrivals = np.arange(128, dtype=np.int64) * _ARRIVAL_NS
    work = service.cumsum(axis=-1)
    idle = np.maximum.accumulate(arrivals - (work - service), axis=-1)
    latency = work + idle - arrivals

    def phases(x):
        return np.take_along_axis(x, index, axis=-1).reshape(*_SHAPE, 4, 32)

    on_time = phases(latency <= _DEADLINE_NS)
    batch_hits = correct.reshape(*_SHAPE, 4, 32, 8).sum(axis=-1)
    timely = (batch_hits * on_time).sum(axis=-1)
    quantiles = [0.50, 0.95, 0.99]
    return {
        "hits": hits,
        "passHits": pass_hits,
        "mismatch": (answers != expected[:, None]).sum(axis=-1),
        "restored": (answers[:, :, 1] == answers[:, :, 3]).sum(axis=-1),
        "wallMs": elapsed,
        "cpuMs": cpu.mean(axis=-1) / 8,
        "passWallMs": phases(wall).sum(axis=-1),
        "passCpuMs": phases(cpu).sum(axis=-1),
        "batchMs": np.moveaxis(np.quantile(wall, quantiles, axis=-1), 0, -1),
        "queueMs": np.moveaxis(np.quantile(latency / 1e6, quantiles, axis=-1), 0, -1),
        "within500": timely.sum(axis=-1),
        "passWithin500": timely,
        "correctPerSecond": 1000 * hits / elapsed,
        "joulesPerCorrect": np.divide(
            energy, hits, out=np.full(_SHAPE, -1.0), where=(energy >= 0) & (hits > 0)
        ),
    }


def _percentiles(values):
    ordered = sorted(values)
    result = []
    for p in (0.50, 0.95, 0.99):
        index = (len(ordered) - 1) * p
        i = int(index)
        result.append(ordered[i] + (index - i) * (ordered[i + 1] - ordered[i]))
    return result


def recount(raw, expected, target, visits):
    """Replay in arrival order, testing each answer against its own pass and deadline."""
    pred, expected, target, wall, cpu, energy, visits = _inputs(
        raw, expected, target, visits
    )
    out = {
        "hits": np.zeros(_SHAPE, dtype=np.int64),
        "passHits": np.zeros((*_SHAPE, 4), dtype=np.int64),
        "mismatch": np.zeros((*_SHAPE, 4), dtype=np.int64),
        "restored": np.zeros(_SHAPE, dtype=np.int64),
        "wallMs": np.empty(_SHAPE),
        "cpuMs": np.empty(_SHAPE),
        "passWallMs": np.empty((*_SHAPE, 4)),
        "passCpuMs": np.empty((*_SHAPE, 4)),
        "batchMs": np.empty((*_SHAPE, 3)),
        "queueMs": np.empty((*_SHAPE, 3)),
        "within500": np.zeros(_SHAPE, dtype=np.int64),
        "passWithin500": np.zeros((*_SHAPE, 4), dtype=np.int64),
        "correctPerSecond": np.empty(_SHAPE),
        "joulesPerCorrect": np.full(_SHAPE, -1.0),
    }
    for m, c in np.ndindex(_SHAPE):
        finish, latencies = 0, []
        next_step = [0] * 32
        follow = {}
        positions = [[] for _ in range(4)]
        for b, days in enumerate(pred[m, c]):
            arrival = b * _ARRIVAL_NS
            finish = max(finish, arrival) + round(float(wall[m, c, b]) * 1e6)
            latencies.append((finish - arrival) / 1e6)
            step, block = visits[c, b].tolist()
            if not (0 <= block < 32 and 0 <= step < 4 and step == next_step[block]):
                raise ValueError("Invalid visit or out-of-order phase for a block")
            next_step[block] += 1
            positions[step].append(b)
            if step == 1:
                follow[block] = days
            for offset, day in enumerate(days):
                row = 8 * block + offset
                if day == target[step, row]:
                    out["hits"][m, c] += 1
                    out["passHits"][m, c, step] += 1
                    if finish <= arrival + _DEADLINE_NS:
                        out["within500"][m, c] += 1
                        out["passWithin500"][m, c, step] += 1
                out["mismatch"][m, c, step] += day != expected[m, step, row]
                if step == 3:
                    out["restored"][m, c] += day == follow[block][offset]
        for step, ix in enumerate(positions):
            out["passWallMs"][m, c, step] = fsum(wall[m, c, ix])
            out["passCpuMs"][m, c, step] = fsum(cpu[m, c, ix])
        seconds = fsum(wall[m, c]) / 1000
        hits = int(out["hits"][m, c])
        out["wallMs"][m, c] = seconds * 1000
        out["cpuMs"][m, c] = fsum(cpu[m, c]) / 1024
        out["batchMs"][m, c] = _percentiles(wall[m, c])
        out["queueMs"][m, c] = _percentiles(latencies)
        out["correctPerSecond"][m, c] = hits / seconds
        if hits and energy[m, c] >= 0:
            out["joulesPerCorrect"][m, c] = energy[m, c] / hits
    return out
