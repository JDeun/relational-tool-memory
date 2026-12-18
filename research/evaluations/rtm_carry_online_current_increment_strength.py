"""R3111–3116. Add strength and movement to the graded trust certificates."""

import json
import sys

import numpy as np
import rtm_carry_online_current_increment_bounds as b
import torch

frozen, delay, trial = b.frozen, b.delay, b.trial
SOURCE = b.SOURCE.with_name("rtm-autoresearch-3110-bounds.json")
LEVELS = {"strength": 144, "movement": 144, "both": 576}


def bucket(x):
    return np.searchsorted([1 / 256, 1 / 64, 1 / 16], np.abs(x), side="right")


def groups(steps, stop, flips, chosen, base, verified):
    ready, _, _ = delay.timeline(steps, stop, flips, chosen)
    support = b.groups(steps, stop, flips, chosen, base, verified)["support"]
    h, p = np.indices(stop.shape)
    origin = base[h, p, (steps[h, stop] + 2).clip(max=63)]
    strength = bucket(verified[h, p, chosen] - base)
    movement = bucket(base - origin[..., None])
    return {
        "strength": support + 36 * strength * ready,
        "movement": support + 36 * movement * ready,
        "both": support + 36 * (strength + 4 * movement) * ready,
    }


def summary(a, q, c):
    out = b.solve(a, q, c)
    out["activeCells"] = int((q.sum(0) > 0).sum())
    out["constraints"] = [
        {
            "target": float(t),
            "entries": [
                [int(i), float(u[i]), float(v[i])]
                for i in np.flatnonzero((u != 0) | (v != 0))
            ],
        }
        for u, v, t in zip(a, q, c, strict=True)
    ]
    return out


def material(lock):
    assert trial.seal.sha(SOURCE) == lock
    ref = json.loads(SOURCE.read_text())
    assert trial.seal.sha(b.SOURCE) == ref["source"]
    prior = json.loads(b.SOURCE.read_text())
    _, doc, y, masks, steps, flips = delay.load(prior["source"])
    with np.load(frozen.data.PATH) as inputs:
        verified = inputs["verified"]
    tables = {k: {name: [] for name in delay.NAMES} for k in LEVELS}
    mass = {k: np.zeros(size) for k, size in LEVELS.items()}
    events = {k: np.zeros(size, dtype=int) for k, size in LEVELS.items()}
    checks = []
    keys = []
    panels = []
    for t, schedule in enumerate(frozen.SCHEDULES):
        pred = dict(zip(trial.NAMES, doc["forecast"][t], strict=True))
        base = pred["none"]
        args = steps, doc["stop"][t], flips, doc["choices"][t]
        cells = groups(*args, base, verified)
        ready = delay.timeline(*args)[0]
        panels.append((pred, cells))
        n, err = delay.prefix.audit(np.stack(list(cells.values()), -1), steps, flips)
        assert err == 0 and n > 0
        checks.append(n)
        for key, cell in cells.items():
            events[key] += np.bincount(cell[ready], minlength=LEVELS[key])
            weight = np.broadcast_to(trial.W[None, :, None], cell.shape)
            mass[key] += np.bincount(
                cell[ready], weights=weight[ready], minlength=LEVELS[key]
            )
        for i, env in enumerate(("usual", "shifted")):
            s = slice(i * 128, (i + 1) * 128)
            for scope, mask in masks.items():
                label = f"{env}/{schedule}/{scope}"
                keys.append(label)
                for name in delay.NAMES:
                    d = pred[name][s] - base[s]
                    linear = 2 * (y[s, None, :] - base[s]) * d
                    target = (
                        prior["rows"][label]["now"][name] if scope == "all" else 0.0
                    )
                    for k, size in LEVELS.items():
                        a, q = b.aggregate(cells[k][s], size, mask[s], linear, d * d)
                        index = len(keys) - 1
                        old = ref["results"]["support"][name]
                        for field, v in (("linear", a), ("penalty", q)):
                            assert (
                                abs(v.reshape(-1, 36).sum(0) - old[field][index]).max()
                                < 1e-12
                            )
                        tables[k][name].append((a, q, target))
    assert keys == ref["keys"]
    return tables, panels, y, masks, keys, checks, mass, events


def replay(panels, y, masks, level, name, x):
    actual = []
    for pred, cells in panels:
        base = pred["none"]
        original = pred[name]
        new = base + x[cells[level]] * (original - base)
        assert new.min() >= -1e-12 and new.max() <= 1 + 1e-12
        for j in (0, 1):
            s = slice(j * 128, (j + 1) * 128)
            for scope, mask in masks.items():
                target = original if scope == "all" else base
                gain = (target[s] - y[s, None, :]) ** 2 - (new[s] - y[s, None, :]) ** 2
                actual.append(np.average(gain, axis=1, weights=trial.W)[mask[s]].mean())
    return np.array(actual)


def report(lock):
    tables, panels, y, masks, keys, checks, mass, events = material(lock)
    out = {}
    for level, group in tables.items():
        out[level] = {}
        for name, rows in group.items():
            a, q, c = map(np.array, zip(*rows, strict=True))
            record = summary(a, q, c)
            actual = replay(
                panels, y, masks, level, name, np.array(record["fractions"])
            )
            error = float(abs(actual - record["gains"]).max())
            assert error < 1e-12
            record["replayError"] = error
            out[level][name] = record
    return {
        "run": 3116,
        "source": lock,
        "keys": keys,
        "results": out,
        "prefix": checks,
        "weightedRequests": {k: v.tolist() for k, v in mass.items()},
        "pathCounts": {k: v.tolist() for k, v in events.items()},
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, allow_nan=False))
