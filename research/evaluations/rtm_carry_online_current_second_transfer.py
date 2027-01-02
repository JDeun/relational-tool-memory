"""R3183–3186. Score second-record choices on five historical sets and R3086 separately."""

import json
import sys

import numpy as np
import rtm_carry_online_current_second_rank as model
import torch

data = model.data
rep = data.rep
score = rep.score
panel = data.panel
SCHEDULES = panel.frozen.SCHEDULES
NAMES = (*score.METHODS, *model.KINDS[:-1])
CONTROLS = tuple(k for k in NAMES if k != "internal")
SEEDS = (318601, 318602)
PILOT = ["d2d286bc14017777571b185f1b176b3c18fb60086f82c6963d479b81b6bb500d", "9b435bad00dc7b295a981438436065f6dc431bd7dbf6e3e065ed270335374579"]
ENVS = ("usual", "shifted")


def choose(first, grid, blind, raw):
    mask = first[..., None] != panel.IDS
    e = grid[..., 0][mask].reshape(*first.shape, 5)
    eligible = np.broadcast_to(panel.IDS, mask.shape)[mask].reshape(e.shape)
    learned = []
    for k in model.KINDS:
        z = model.rank.logits(torch.from_numpy(e), torch.from_numpy(raw[k])).numpy()
        j = 4 - z[..., ::-1].argmax(-1)
        learned.append(np.take_along_axis(eligible, j[..., None], -1)[..., 0])
    direct = score.select(grid, blind, first)
    np.testing.assert_array_equal(learned[-1], direct[1])
    c = np.concatenate((direct, np.stack(learned[:-1])))
    assert (c != first).all() and c.max() < 6 and c.min() >= 0
    return c


def evaluate(batch, raw):
    doc, steps, flips, b, first, _, y, masks = batch
    h, p = np.indices(flips.shape)
    gains = {}
    choices = []
    audits = []
    for t, s in enumerate(SCHEDULES):
        c = choose(
            first[t], doc["grid"][t], doc["blind"][t], {k: v[t] for k, v in raw.items()}
        )
        pred = doc["pairs"][t, h, p, c]
        count, err = panel.prefix.audit(np.moveaxis(pred, 0, -1), steps, flips)
        assert count > 0 and err < 1e-10
        gain = np.average(
            (b - y[:, None, :]) ** 2 - (pred - y[:, None, :]) ** 2,
            axis=2,
            weights=score.W,
        )
        gains[s] = gain
        choices.append(c)
        audits.append([count, err])
    return gains, masks, np.stack(choices), audits


def pooled(records):
    keys = {}
    for s in SCHEDULES:
        g = np.stack([v[0][s] for v in records])
        masks = {k: np.stack([v[1][k] for v in records]) for k in score.TARGETS}
        keys[s] = (g, masks)
    return keys


def single(keys):
    rows = {}
    for i, env in enumerate(ENVS):
        sl = slice(128 * i, 128 * (i + 1))
        for s, (g, masks) in keys.items():
            for phase, m in masks.items():
                selected = m[0, sl]
                values = g[0, :, sl][:, selected].mean(-1)
                rows[f"{env}/{s}/{phase}"] = {
                    "count": int(selected.sum()),
                    "mean": dict(zip(NAMES, values.tolist(), strict=True)),
                }
    return rows


def summary(records, rows):
    choices = np.stack([r[2] for r in records])
    changed = {}
    for i, env in enumerate(ENVS):
        for t, s in enumerate(SCHEDULES):
            c = choices[:, t, :, 128 * i : 128 * (i + 1)]
            diff = (
                (c != c[:, NAMES.index("internal") : NAMES.index("internal") + 1])
                @ score.W
            ).mean((0, 2))
            changed[f"{env}/{s}"] = dict(zip(NAMES, diff.tolist(), strict=True))
    full = [r["mean"] for tag, r in rows.items() if tag.endswith("/all")]
    guard = [r["mean"] for tag, r in rows.items() if not tag.endswith("/all")]
    assert len(guard) == 20 and len(full) == 4
    return {
        "changes": changed,
        "wins": {k: sum(v["internal"] > v[k] for v in full) for k in CONTROLS},
        "protected": {k: sum(v[k] >= 0 for v in guard) for k in NAMES},
        "rows": rows,
    }


def report(lock):
    assert panel.seal.sha(model.PATH) == lock
    with np.load(model.PATH) as f:
        assert str(f["weight"]) == model.WEIGHT and list(f["runs"]) == list(data.RUNS)
        assert list(f["receipts"]) == [panel.seal.sha(data.PATHS[n]) for n in data.RUNS]
        raw = {k: f[k][f["index"]] for k in model.KINDS}
        assert not raw["relationOff"].any()
    records = []
    for i, (n, batch, _, _) in enumerate(rep.development(data.LOCKS[:-1])):
        assert n == data.RUNS[i]
        records.append(evaluate(batch, {k: v[i] for k, v in raw.items()}))
        print(n, file=sys.stderr, flush=True)
    pilot = [evaluate(score.load(*PILOT), {k: v[-1] for k, v in raw.items()})]
    rows, tests = rep.stats(
        NAMES, [("internal", k) for k in CONTROLS], pooled(records), ENVS, SEEDS
    )
    assert len(tests["contrasts"]) == 32
    results = {
        "five": summary(records, rows),
        "pilot": summary(pilot, single(pooled(pilot))),
    }
    pass_all = all(
        v["lower"] is not None and v["lower"] > 0 for v in tests["contrasts"].values()
    )
    passes = (
        pass_all
        and min(results["pilot"]["wins"].values()) == 4
        and all(r["protected"]["internal"] == 20 for r in results.values())
    )
    return {
        "run": 3186,
        "scores": lock,
        "names": NAMES,
        "trials": data.RUNS,
        "tests": tests,
        "draws": rep.DRAWS,
        "seeds": SEEDS,
        "audit": {
            n: {"prefix": v[3], "choices": v[2].tolist()}
            for n, v in zip(data.RUNS, records + pilot, strict=True)
        },
        **results,
        "pass": passes,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(*sys.argv[1:]), sort_keys=True, allow_nan=False))
