"""R2569–2572. One additional write on a change of leading hypothesis."""

import json
import sys
from contextlib import redirect_stdout

import numpy as np
import rtm_carry_online_current_pool_refresh_score as full
import torch

reader = full.reader
stable = full.stable
fit = full.fit
score = full.score
train = full.train
original = full.original
joint = full.joint
gate = full.gate
MAIN = (*full.MAIN, "next", "last", "each")
REF = "679612176ce7c70a24c95affe46f1f75c83e8d9adae8b2fb35bba00a30e5f983"


def triggers(states, stop):
    """Record exactly one next, last or first-switch write for each path."""
    assert states.shape == (*stop.shape, 8, 3) and np.isfinite(states).all()
    choices = states.argmax(-1)
    initial = np.take_along_axis(choices, stop[..., None], -1)[..., 0]
    fired = np.zeros(stop.shape, bool)
    at = np.full_like(stop, 7)
    for t in range(1, 8):
        update = (stop < t) & ~fired & (choices[..., t] != initial)
        at[update] = t
        fired |= update
    assert (at > stop).all() and (at <= 7).all()
    return {"internal": at, "next": stop + 1, "last": np.full_like(stop, 7)}, fired


def visibility(steps, stop, at, active):
    h, _ = np.indices(stop.shape)
    due = steps[h, stop] + 2
    np.testing.assert_array_equal(active, np.arange(64) >= due[..., None])
    reached = np.arange(64) >= steps[h, at, None]
    use = active & reached
    # Only the observable portion may enter the decision trace.
    visible = np.where(use, at[..., None] + 1, 0)
    assert (use.sum(-1) > 0).all()
    assert (np.diff(use.astype(int), axis=-1) >= 0).all()
    assert (at > stop).all()
    return use, visible


def forecasts(replay, ctx, stop, raw, weights, baseline, models, table):
    pred, audit = full.forecasts(
        replay, ctx, stop, raw, weights, baseline, models, table
    )
    pred["each"] = pred.pop("internal")
    audit["each"] = audit.pop("internal")
    audit["eachUpdates"] = audit.pop("updates")
    index, v = table
    _, _, active, b, f = full.prior.prev.inputs(replay, ctx, stop)
    with np.load(train.data.old.data.PATH) as src:
        states = src["test_x"][..., 1, [2, 3, 1]]
    modes, switched = triggers(states, stop)
    h, p = np.indices(stop.shape)
    first = index[h, p, reader.FIRST[stop]]
    mismatch = v["raw"][first][..., 11].astype(int)
    key = fit.groups(b, f, mismatch, stop, active, False)["disagree"]
    mass = (abs(f - b) > 1e-12) * train.W[None, :, None]
    w = np.broadcast_to(train.W, stop.shape)
    audit["switchRate"] = float(np.average(switched, weights=w))
    for mode, at in modes.items():
        use, visible = visibility(ctx[1], stop, at, active)
        count, err = score.trial.prefix.audit(visible, ctx[1], ctx[2])
        assert count > 0 and err == 0
        idx = index[h, p, reader.FIRST[stop] + at - stop]
        np.testing.assert_array_equal(v["raw"][idx][..., 13:16], states[h, p, at])
        calls = int(active.any(-1).sum() + use.any(-1).sum())
        assert calls == 2 * stop.size
        histogram = np.bincount(at.ravel(), weights=w.ravel(), minlength=8) / w.sum()
        audit[mode + "Timing"] = {
            "calls": calls,
            "observations": histogram.tolist(),
            "unique": len(np.unique(np.stack([first, idx]))),
            "atReceipt": float(
                np.average(ctx[1][h, at] <= ctx[1][h, stop] + 2, weights=w)
            ),
        }
        for k in v if mode == "internal" else ["internal"]:
            name = k if mode == "internal" else mode
            theta = models["internal" if k == "relationOff" else k]
            z = v[k]
            initial = np.tanh(raw[k][h, p, stop]) if k == "internal" else z[first]
            a0 = original.adjust(key, baseline, initial, theta)
            a1 = original.adjust(key, baseline, z[idx], theta)
            a = np.where(active, np.where(use, a1, a0), 0.0)
            q = b + (f - b) * a
            np.testing.assert_array_equal(q[~active], b[~active])
            if k == "internal":
                np.testing.assert_array_equal(q[~use], pred["original"][~use])
            n, err = score.trial.prefix.audit(np.stack([a, q], -1), ctx[1], ctx[2])
            assert n == count and err < 1e-10
            pred[name] = q
            audit[name] = {
                "prefixes": n,
                "error": err,
                "mean": float(np.average(a, weights=mass)),
                "ignored": float(np.average(a == 0, weights=mass)),
            }
    assert set(pred) == {"none", "internal", *MAIN}
    return pred, audit


def qualified(rows, profiles):
    assert len(rows) == 60 and len(profiles) == 2
    return all(
        r["lower"] is not None and r["lower"] > 0 for r in rows.values()
    ) and all(
        p["protected"][k]["mean"] >= 0 for p in profiles.values() for k in score.PROTECT
    )


def report(replay, lock):
    raw, _, weights, _ = joint.verify(gate.cf.SOURCE)
    ref_path = train.PATH.with_name("rtm-autoresearch-2568-refresh.json")
    assert fit.centers.model.sha(ref_path) == REF
    ref = json.loads(ref_path.read_text())
    ctx = joint.old.score.test.prepare(replay)
    baseline, models = original.material(stable.LOCK)
    table = full.load(lock, raw)
    early = ctx[4]["internal"]
    rows = {}
    samples = []
    profiles = {}
    for name, stop in (("alarm", early), ("fourth", np.full_like(early, 3))):
        pred, audit = forecasts(
            replay, ctx, stop, raw, weights, baseline, models, table
        )
        loss, masks = score.trial.review.previous.risks(np.stack(list(pred.values())))
        risk = dict(zip(pred, loss, strict=True))
        brier = {k: float(v.mean()) for k, v in risk.items()}
        for k in ("none", "full", "trace_mlp", "group", "original", "each"):
            np.testing.assert_allclose(
                brier[k],
                ref["profiles"][name]["brier"]["internal" if k == "each" else k],
                rtol=0,
                atol=1e-13,
            )
        protected = {
            k: score.trial.compare(risk["none"] - risk["internal"], masks[k], ctx[-1])
            for k in score.PROTECT
        }
        group_return = score.trial.compare(
            risk["full"] - risk["group"], masks["returnedRule"], ctx[-1]
        )
        profiles[name] = {
            "groupOverFullReturn": group_return,
            "audit": audit,
            "protected": protected,
            "brier": brier,
        }
        for key in MAIN:
            for phase in score.TARGET:
                r, draw = gate.cf.study.contrast(
                    risk[key] - risk["internal"], masks[phase], ctx[-1]
                )
                rows[f"{name}/{key}/{phase}"] = r
                samples.append(draw)
    assert len(ctx[-1]) == 20000
    critical, lower = gate.cf.study.simultaneous(
        np.array([r["mean"] for r in rows.values()]), np.column_stack(samples)
    )
    for i, r in enumerate(rows.values()):
        r["lower"] = None if lower is None else float(lower[i])
    return {
        "run": 2572,
        "train": stable.LOCK,
        "reads": lock,
        "reference": REF,
        "profiles": profiles,
        "critical": critical,
        "rows": rows,
        "pass": qualified(rows, profiles),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    with redirect_stdout(sys.stderr):
        out = report(score.trial.prior.replay(), sys.argv[1])
    print(json.dumps(out, sort_keys=True, indent=2, allow_nan=False))
