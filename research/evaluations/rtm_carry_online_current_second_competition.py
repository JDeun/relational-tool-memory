"""R3208–3210. Compare learned pair allocation under exactly matched review counts."""

import json
import sys

import numpy as np
import rtm_carry_online_current_second_allocation as prev
import rtm_carry_online_current_second_compete as fit
import torch

pair = prev.pair
study = pair.study
NAMES = (*pair.NAMES, "previous")
SEEDS = (321001, 321002)
PRIOR = "24695dc98fd5a152d6af66207054a82f8110198a038a2dc1afc044cc009020e7"
OLD = "ede80eb79b8493dff0f593c8bac9ca7822e777e1c0cc79512fd3bd44cada2b32"
BASE = fit.PATH.with_name("rtm-autoresearch-3202-second-allocation.json")


def load(lock):
    assert fit.model.sha(fit.PATH) == lock and fit.model.sha(BASE) == OLD
    assert (
        fit.model.sha(fit.old.PATH) == PRIOR
        and fit.model.sha(fit.old.base.PATH) == fit.old.INPUT
    )
    with (
        np.load(fit.PATH) as f,
        np.load(fit.old.PATH) as g,
        np.load(fit.old.base.PATH) as ref,
    ):
        assert str(f["input"]) == fit.old.INPUT and str(f["train"]) == fit.old.TRAIN
        assert f["audit"].max() < 1e-8 and f["ordinary"].tolist() == [6, 0]
        idx = f["index"]
        pick = f["unique"][idx]
        np.testing.assert_array_equal(pick, ref["index"][..., -1])
        raw = {k: f[k][idx] for k in (*pair.KINDS, "relationOff")}
        assert not raw["relationOff"].any()
        raw["previous"] = g["internal"][pick]
    return raw


def priority(grid, blind, raw):
    e, v = grid[..., 0], grid[..., 3]
    old = np.log(v + 1e-8) + 2 * np.tanh(raw["previous"])
    values = [np.zeros_like(e), e, v, blind[..., 3]]
    values.extend(np.log(e + 1e-5) + 2 * np.tanh(raw[k]) for k in pair.KINDS)
    return np.stack([*values, old])


def evaluate(batch, ids, raw):
    doc, steps, _, _, first, one, y, masks = batch
    assert (first < 4).all()
    gains = {}
    marginals = []
    differences = []
    for t, s in enumerate(study.trial.SCHEDULES):
        grid = doc["grid"][t, :, :, 5]
        blind = doc["blind"][t, :, :, 5]
        z = priority(grid, blind, {k: v[t] for k, v in raw.items()})
        m, w = pair.allocate(z[:, ids])
        _, off = pair.allocate(
            np.log(grid[ids, :, 0] + 1e-5) + 2 * np.tanh(raw["relationOff"][t, ids])
        )
        np.testing.assert_array_equal(off, w[NAMES.index("error")])
        pred = doc["pairs"][t, :, :, 5]
        change = (one[t] - pred) * (one[t] + pred - 2 * y[:, None])
        assert not np.where(
            np.arange(64) < steps[:, 5, None, None] + 2, change, 0
        ).any()
        gains[s] = np.einsum("khp,hpr,p->khr", m, change[ids], pair.W)
        marginals.append(m)
        gap = abs(w - w[NAMES.index("internal")])
        differences.append(np.einsum("khab,a,b->kh", gap, pair.W, pair.W))
    return (
        gains,
        {k: m[ids] for k, m in masks.items()},
        np.stack(marginals),
        np.stack(differences),
    )


def report(lock):
    raw = load(lock)
    previous = json.loads(BASE.read_text())
    records = []
    audit = {}
    for i, (n, batch) in enumerate(study.batches()):
        assert n == study.data.RUNS[i]
        ids = pair.order(n)
        old = previous["audit"][str(n)]
        np.testing.assert_array_equal(old["ids"], ids)
        record = evaluate(batch, ids, {k: v[i] for k, v in raw.items()})
        np.testing.assert_array_equal(
            record[2][:, [0, 1, 2, 3, -1]], np.asarray(old["marginal"])[:, :5]
        )
        records.append(record)
        audit[n] = {"ids": ids.tolist(), "marginal": record[2].tolist()}
        print(n, file=sys.stderr, flush=True)
    doc = prev.summarize(records, NAMES, SEEDS)
    for group in ("five", "pilot"):
        for tag, row in doc[group]["rows"].items():
            ref = previous[group]["rows"][tag]["mean"]
            for k in (*pair.BASE, "previous"):
                assert (
                    abs(row["mean"][k] - ref["internal" if k == "previous" else k])
                    < 1e-15
                )
    return {
        "run": 3210,
        "scores": lock,
        "baseline": OLD,
        "trials": study.data.RUNS,
        "audit": audit,
        **doc,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(*sys.argv[1:]), sort_keys=True, allow_nan=False))
