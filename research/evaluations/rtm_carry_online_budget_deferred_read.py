"""R4137-4144. Replay causal, on-demand lookups with no final target packets."""

import argparse
import json

import numpy as np
import rtm_carry_online_budget_clock_table as clock
import rtm_carry_online_budget_frozen_score as score
import torch

forecast = clock.forecast
REGISTER = "e7fda26748d59c3fc3f4fcf867518022536ba298"
THRESHOLDS = {"exact": 0.0, "small": 1e-12}


def source(i):
    if i < 0:
        dev = forecast.replay()
        dev["signals"] = dev["signals"][[0, 2]]
        return dev, {"development": 3456}
    d, f, ab, _ = forecast.export.load(i)
    first = f["initial_index"].reshape(2, 256, 9)
    last = first.copy()
    last[:, f["use"]] = f["refresh_index"].reshape(2, -1, 9)
    error = f["grid"][..., 5, 0]
    table = json.loads(forecast.port.base.TABLE.read_text())["development"][
        "direction"
    ]["beta"]
    assert forecast.sha(forecast.port.base.TABLE) == forecast.port.base.TABLE_LOCK
    doc = {
        "signals": np.tanh(f["scores"][:, :, [0, 1, 5, 4, 3]]),
        "indices": np.stack([first, last]),
        "steps": d["steps"],
        "flips": d["flips"],
        "one": f["one"],
        "two": f["pairs"][..., 5, :],
        "ab": ab,
        "error": error,
        "prob": forecast.old.allocation(error),
        "table": np.asarray(table),
    }
    assert not doc["signals"][:, :, 2].any()
    return doc, {
        "scores": forecast.sha(forecast.pred.output(i)),
        "cross": str(f["crossed"]),
        "input": str(f["input"]),
    }


def schedule(steps, move, threshold):
    u = steps[:, 5] + 2
    v = steps[:, 6]
    calls = np.zeros_like(move, dtype=bool)
    used = calls.copy()
    saved = np.zeros(move.shape[:2], bool)
    stage = np.zeros(len(u), int)
    stages = np.zeros((len(u), 64), int)
    for tick in range(64):
        arrived = tick == u
        update = (tick == v) & (tick > u)
        saved[arrived | update] = False
        stage[update] = 1
        stages[:, tick] = stage
        need = (tick >= u[:, None]) & (abs(move[:, :, tick]) > threshold)
        calls[:, :, tick] = need & ~saved
        saved |= need
        used[:, :, tick] = saved
    # A separate full-history accounting checks the online call schedule.
    for slot in range(2):
        mask = (stages[:, None] == slot) & (np.arange(64) >= u[:, None, None])
        active = (abs(move) > threshold) & mask
        np.testing.assert_array_equal((calls & mask).sum(-1), active.any(-1))
        np.testing.assert_array_equal(
            used & mask, np.maximum.accumulate(active, axis=-1) & mask
        )
    return calls, used, stages


def verify(geo, doc, t, calls, used, stages, threshold):
    first, move, cell, _, late = geo
    np.testing.assert_array_equal(stages[:, None], late.astype(int))
    bank = doc["signals"].transpose(3, 0, 1, 2, 4)
    assert bank.shape[1:] == (2, 5, 5, 2)
    cache = np.zeros((256, 9, *bank.shape[1:]))
    stack = np.empty((256, 9, 64, 2, 5, 5))
    ids = doc["indices"][:, t]
    for tick in range(64):
        # A single lookup fills both directions for this path and stage.
        a, b = np.where(calls[:, :, tick])
        cache[a, b] = bank[ids[stages[a, tick], a, b]]
        cache[~used[:, :, tick]] = 0
        a, b = np.where(used[:, :, tick])
        frame = np.broadcast_to(
            first[:, :, tick, None, None, None], stack[:, :, tick].shape
        ).copy()
        delta = move[a, b, tick]
        s = cache[a, b, :, :, :, (delta < 0).astype(int)]
        base = doc["table"][cell[a, b, tick], None, None, None]
        rate = base + s * np.where(s < 0, base, 1 - base)
        frame[a, b] += rate * delta[:, None, None, None]
        stack[:, :, tick] = frame
    h, r, k = np.where(move != 0)
    pos = ids[stages[h, k], h, r]
    sig = bank[pos, :, :, :, (move[h, r, k] < 0).astype(int)]
    prior = doc["table"][cell[h, r, k], None, None, None]
    alpha = prior + sig * np.where(sig < 0, prior, 1 - prior)
    direct = first[h, r, k, None, None, None] + move[h, r, k, None, None, None] * alpha
    out = stack[h, r, k]
    assert np.array_equal(out[used[h, r, k]], direct[used[h, r, k]])
    zero = move == 0
    assert not (stack[zero] - first[zero, None, None, None]).any()
    diff = float(abs(out - direct).max())
    losses = [float(abs((out - y) ** 2 - (direct - y) ** 2).max()) for y in (0, 1)]
    assert diff <= threshold and max(losses) <= 2 * threshold
    audit = forecast.common.factor.panel.prefix.audit
    n, err = audit(calls.astype(float), doc["steps"], doc["flips"])
    n2, err2 = audit(stack, doc["steps"], doc["flips"])
    assert n == n2 and n > 0
    return {
        "maxPrediction": diff,
        "maxBrier": losses,
        "prefixComparisons": n,
        "callMismatch": float(err),
        "prefixError": float(err2),
    }


def evaluate(i):
    doc, meta = source(i)
    results = {}
    for mode, eps in THRESHOLDS.items():
        fields = {}
        touched = set()
        for t, name in enumerate(forecast.SCHEDULES):
            geo = clock.geometry(doc, t)
            calls, used, stage = schedule(doc["steps"], geo[1], eps)
            audit = verify(geo, doc, t, calls, used, stage, eps)
            h, r, k = np.where(calls)
            ids = doc["indices"][stage[h, k], t, h, r]
            touched.update(ids.tolist())
            before = np.broadcast_to((1 + stage[:, -1])[:, None], (256, 9))
            counts = np.stack([before, calls.sum(-1)]).astype(float)
            assert (counts[0] >= counts[1]).all()
            for j, env in enumerate(("usual", "shifted")):
                sl = slice(128 * j, 128 * j + 128)
                w = doc["prob"][t, sl]
                eager, lazy = (counts[:, sl] * w).sum(-1).mean(-1)
                estimates = []
                for start in range(sl.start, sl.stop, 32):
                    b = slice(start, start + 32)
                    paired = score.checks.pairs(doc["error"][t, b], counts[:, b])
                    estimates.append(paired.mean(0))
                np.testing.assert_allclose(
                    [eager, lazy], np.mean(estimates, axis=0), rtol=0, atol=2e-14
                )
                fields[f"{env}/{name}"] = {
                    "eager": float(eager),
                    "lazy": float(lazy),
                    "saved": float(1 - lazy / eager),
                }
            fields[name] = audit
        ok = all(
            v["saved"] >= 0.2
            if "/" in k
            else v["callMismatch"] == 0 and v["prefixError"] < 1e-10
            for k, v in fields.items()
        )
        all_ids = np.unique(doc["indices"])
        assert set(all_ids) == set(range(doc["signals"].shape[3]))
        results[mode] = {
            "rows": fields,
            "eagerUnique": len(all_ids),
            "lazyUnique": len(touched),
            "qualifies": ok,
        }
    return {"source": meta, "modes": results}


def exercise():
    # Test cache invalidation and two delayed calls without using test data.
    steps = np.tile([1, 2, 3, 4, 5, 6, 16, 40], (256, 1))
    move = np.zeros((2, 256, 9, 64))
    move[:, ::2, :, 9] = 2**-42
    move[:, ::2, :, 12] = 0.1
    move[:, ::2, :, 13] = -0.2
    move[:, ::4, :, 16] = -(2**-42)
    move[:, ::4, :, 19] = -0.15
    move[:, ::4, :, 20] = 0.12
    a = np.full_like(move, 0.5)
    doc = {
        "one": a,
        "two": a + move,
        "ab": a + move,
        "steps": steps,
        "flips": np.zeros((256, 9), int),
        "prob": np.ones((2, 256, 9)) / 18,
        "indices": np.broadcast_to(np.arange(2)[:, None, None, None], (2, 2, 256, 9)),
        "table": np.full(256, 0.5),
        "signals": np.broadcast_to(
            np.array([[0.6, -0.4], [-0.9, 0.8]]), (2, 5, 5, 2, 2)
        ),
    }
    geo = clock.geometry(doc, 0)
    for eps in THRESHOLDS.values():
        calls, used, stage = schedule(steps, geo[1], eps)
        expected = np.zeros_like(calls)
        expected[::2, :, 12 if eps else 9] = True
        expected[::4, :, 19 if eps else 16] = True
        np.testing.assert_array_equal(calls, expected)
        assert not used[2::4, :, 16:].any()
        x = verify(geo, doc, 0, calls, used, stage, eps)
        assert x["callMismatch"] == x["prefixError"] == 0
        assert bool(x["maxPrediction"]) == bool(eps)
        assert all(bool(v) == bool(eps) for v in x["maxBrier"])


def report(n):
    exercise()
    forecast.pred.locks()
    panels = {str(i + 1) if i >= 0 else "dev": evaluate(i) for i in range(-1, n)}
    return {
        "run": 4144,
        "registration": REGISTER,
        "thresholds": THRESHOLDS,
        "panels": panels,
        "panelCount": n,
        "complete": n == 4,
        "timingCandidate": {
            key: all(v["modes"][key]["qualifies"] for v in panels.values())
            if n == 4
            else None
            for key in THRESHOLDS
        },
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--panels", type=int, choices=range(5), default=4)
    print(
        json.dumps(
            report(parser.parse_args().panels),
            indent=2,
            allow_nan=False,
            sort_keys=True,
        )
    )
