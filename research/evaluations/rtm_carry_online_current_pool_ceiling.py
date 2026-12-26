"""R2573–2576. Hindsight upper bounds on improving only the time of a read."""

import json
import sys
from contextlib import redirect_stdout

import numpy as np
import rtm_carry_online_current_pool_switch as trial
import torch

full = trial.full
stable = trial.stable
score = trial.score
REF = "a96dfeeca2be3a3e989c5ed74edadb01a188a457f22afba4a2f6c6f0024b4bca"
LOCK = "73a27ddd2f7d2d00edc2ab6f084914379a015cbcd6b2fd1586771c878cdcb477"
TARGET = ("all", "returnedRule")


def weighted(loss, mask, w):
    assert mask.any()
    return np.einsum("...hpt,ht,p->...hp", loss, mask, w) / mask.sum()


def optimize(loss, masks, w, reference):
    """One selection per path vs independent choices at each request."""
    assert np.isfinite(loss).all() and (loss >= 0).all()
    assert (w >= 0).all() and abs(w.sum() - 1) < 1e-12
    totals = np.stack([weighted(loss, m, w) for m in masks])
    minimum = loss.min(axis=0)
    flexible = np.array([weighted(minimum, m, w).sum() for m in masks])
    exact = totals.min(axis=1).sum((1, 2))
    assert (flexible <= exact + 1e-12).all()
    axes = np.linspace(0.0, 1.0, 101)
    envelope = []
    witness = []
    for t in axes:
        costs = t * totals[0] + (1 - t) * totals[1]
        selected = costs.argmin(0)
        gains = reference - np.take_along_axis(
            totals, selected[None, None], axis=1
        ).sum((1, 2, 3))
        optimum = t * reference[0] + (1 - t) * reference[1] - costs.min(0).sum()
        assert abs(t * gains[0] + (1 - t) * gains[1] - optimum) < 1e-12
        envelope.append(float(optimum))
        witness.append(gains)
    gap = reference - flexible
    best = int(np.argmax(np.min(witness, axis=1)))
    tight = int(np.argmin(envelope))
    assert min(witness[best]) <= envelope[tight] + 1e-12
    assert envelope[tight] <= gap.min() + 1e-12
    np.testing.assert_allclose(
        [envelope[-1], envelope[0]], reference - exact, rtol=0, atol=1e-12
    )
    return {
        "once": {
            "risk": exact.tolist(),
            "gain": (reference - exact).tolist(),
            "upper": envelope[tight],
            "weight": float(axes[tight]),
            "curve": envelope,
            "witness": witness[best].tolist(),
            "excluded": bool(envelope[tight] < -1e-12),
        },
        "perStep": {
            "risk": flexible.tolist(),
            "gain": gap.tolist(),
            "upper": float(gap.min()),
            "excluded": bool(gap.min() < -1e-12),
        },
    }


def alternatives(ctx, stop, inputs, table, baseline, params, pred):
    index, v = table
    h, p = np.indices(stop.shape)
    first = full.reader.FIRST[stop]
    wrong = v["raw"][index[h, p, first]][..., 11].astype(int)
    _, _, active, b, f = inputs
    key = full.fit.groups(b, f, wrong, stop, active, False)["disagree"]
    start = pred["original"]
    # Action 0 keeps the original read. Earlier ineligible slots repeat action 0.
    options = [start]
    for t in range(1, 8):
        slot = first + np.maximum(t - stop, 0)
        features = v["internal"][index[h, p, slot]]
        q = full.original.adjust(key, baseline, features, params["internal"])
        use = (
            active & (t > stop[..., None]) & (np.arange(64) >= ctx[1][:, t, None, None])
        )
        options.append(np.where(use, b + (f - b) * q, start))
    values = np.stack(options)
    with np.load(trial.train.data.old.data.PATH) as src:
        states = src["test_x"][..., 1, [2, 3, 1]]
    choices, _ = trial.triggers(states, stop)
    for k, at in choices.items():
        np.testing.assert_allclose(values[at, h, p], pred[k], rtol=0, atol=1e-13)
    latest = (ctx[1][..., None] <= np.arange(64)).sum(1) - 1
    ix = np.where(
        active & (latest[:, None, :] > stop[..., None]), latest[:, None, :], 0
    )
    current = np.take_along_axis(values, ix[None], axis=0)[0]
    np.testing.assert_allclose(current, pred["each"], rtol=0, atol=1e-13)
    return values


def report(replay):
    path = trial.train.PATH.with_name("rtm-autoresearch-2572-switch.json")
    assert stable.model.sha(path) == REF
    ref = json.loads(path.read_text())
    assert ref["reads"] == LOCK and ref["train"] == stable.LOCK
    raw, _, weights, _ = trial.joint.verify(trial.gate.cf.SOURCE)
    ctx = trial.joint.old.score.test.prepare(replay)
    baseline, params = full.original.material(stable.LOCK)
    table = full.load(LOCK, raw)
    validation = score.trial.review.previous
    y = validation.score.prior.prev.source.direct.load()[3].reshape(384, 1, 64)
    data = {}
    alarm = ctx[4]["internal"]
    for name, stop in (("alarm", alarm), ("fourth", np.full_like(alarm, 3))):
        pred, _ = trial.forecasts(
            replay, ctx, stop, raw, weights, baseline, params, table
        )
        inputs = full.prior.prev.inputs(replay, ctx, stop)
        predictions = alternatives(ctx, stop, inputs, table, baseline, params, pred)
        loss = (predictions - y) ** 2
        errors, masks = validation.risks(np.stack(list(pred.values())))
        active = [masks[k].reshape(384, 64) for k in TARGET]
        costs = {}
        for k, r in zip(pred, errors, strict=True):
            means = np.array([r[masks[t]].mean() for t in TARGET])
            np.testing.assert_allclose(
                means,
                [weighted((pred[k] - y) ** 2, m, trial.train.W).sum() for m in active],
                rtol=0,
                atol=1e-12,
            )
            assert abs(means[0] - ref["profiles"][name]["brier"][k]) < 1e-12
            costs[k] = means
        for k in trial.MAIN:
            for j, t in enumerate(TARGET):
                expected = ref["rows"][f"{name}/{k}/{t}"]["mean"]
                assert abs(costs[k][j] - costs["internal"][j] - expected) < 1e-12
        best = [min(trial.MAIN, key=lambda k, j=j: costs[k][j]) for j in range(2)]
        reference = np.array([costs[k][j] for j, k in enumerate(best)])
        out = optimize(loss, active, trial.train.W, reference)
        assert (
            np.array(out["once"]["risk"])
            <= np.min(
                [costs[k] for k in ("original", "internal", "next", "last")], axis=0
            )
            + 1e-12
        ).all()
        assert (np.array(out["perStep"]["risk"]) <= costs["each"] + 1e-12).all()
        data[name] = {
            "best": best,
            "reference": reference.tolist(),
            "brier": {k: v.tolist() for k, v in costs.items()},
            **out,
        }
    return {"run": 2576, "source": REF, "targets": list(TARGET), "schedules": data}


if __name__ == "__main__":
    torch.set_num_threads(1)
    with redirect_stdout(sys.stderr):
        result = report(score.trial.prior.replay())
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
