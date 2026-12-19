"""R2565–2568. Keep the same experience and read the latest available relation."""

import json
import sys
from contextlib import redirect_stdout

import numpy as np
import rtm_carry_online_current_pool_refresh as reader
import rtm_carry_online_current_pool_stability_score as prior
import torch

stable = prior.stable
fit = prior.fit
original = prior.original
train = prior.train
score = prior.score
gate = prior.gate
joint = prior.joint
MAIN = prior.MAIN


def load(lock, raw):
    assert stable.model.sha(reader.PATH) == lock
    x = reader.inputs()
    with np.load(reader.PATH) as doc:
        assert (
            tuple(doc["names"]) == reader.READ
            and str(doc["source"]) == reader.folded.SOURCE
        )
        np.testing.assert_array_equal(doc["ordinary"], [6, 0])
        assert doc["error"] < 1e-8 and doc["checks"].max() < 1e-8
        assert doc["setup"] > 0 and (doc["seconds"] > 0).all()
        u, index = doc["rows"], doc["index"]
        np.testing.assert_array_equal(u[index], x)
        np.testing.assert_array_equal(np.unique(index), np.arange(len(u)))
        values = doc["scores"]
        assert (
            values.shape == (len(reader.READ), len(u), 4) and np.isfinite(values).all()
        )
        scores = dict(zip(reader.READ, values, strict=True))
        for k, s in scores.items():
            np.testing.assert_allclose(
                s[index[:, :, reader.FIRST]], raw[k], rtol=0, atol=1e-8
            )
        assert not scores["relationOff"].any() and not scores["experienceOff"].any()
        v = {k: np.tanh(scores[k]) for k in (*fit.centers.READ, "relationOff")}
        v["raw"] = u.reshape(-1, 16)
    return index, v


def indices(steps, stop, active):
    h, _ = np.indices(stop.shape)
    assert (np.diff(steps, axis=1) > 0).all() and stop.min() >= 0 and stop.max() < 4
    time = np.arange(64)
    np.testing.assert_array_equal(active, time >= steps[h, stop, None] + 2)
    latest = (steps[..., None] <= time).sum(1) - 1
    current = np.where(active, latest[:, None, :], stop[..., None])
    assert (current >= stop[..., None]).all()
    slot = reader.FIRST[stop][..., None] + current - stop[..., None]
    np.testing.assert_array_equal(reader.T[slot], current)
    np.testing.assert_array_equal(
        reader.S[slot], np.broadcast_to(stop[..., None], slot.shape)
    )
    changed = current != stop[..., None]
    assert not changed[~active].any()
    return slot, changed


def updated(key, baseline, values, params):
    mean = np.asarray(params["centers"])[key]
    coef = np.asarray(params["coef"])[key]
    return np.clip(
        baseline[key] + np.einsum("...i,...i->...", values - mean, coef), 0, 1
    )


def forecasts(replay, ctx, stop, raw, weights, baseline, models, table):
    index, v = table
    inputs = prior.prev.inputs(replay, ctx, stop)
    pred, audit = prior.prev.forecasts(inputs, ctx, {"trace_mlp": weights["trace_mlp"]})
    _, _, active, b, f = inputs
    slot, changed = indices(ctx[1], stop, active)
    h, p = np.indices(stop.shape)
    which = index[h[..., None], p[..., None], slot]
    first = index[h, p, reader.FIRST[stop]]
    src = v["raw"][first].reshape(*stop.shape, 2, 8)
    key = fit.groups(b, f, src[..., 1, 3].astype(int), stop, active, False)["disagree"]
    controls = {
        "group": baseline[key],
        "original": original.adjust(
            key, baseline, np.tanh(raw["internal"][h, p, stop]), models["internal"]
        ),
    }
    audit["updates"] = {"visible": int(active.sum()), "later": int(changed.sum())}
    new = active.copy()
    new[..., 1:] &= (~active[..., :-1]) | (slot[..., 1:] != slot[..., :-1])
    audit["updates"]["calls"] = int(new.sum())
    audit["updates"]["unique"] = len(np.unique(which[new]))
    audit["updates"]["firstCalls"] = int(active.any(-1).sum())
    seen = np.where(active, slot + 1, 0)
    count, err = score.trial.prefix.audit(seen, ctx[1], ctx[2])
    assert count > 0 and err == 0
    for k, z in v.items():
        params = models["internal" if k == "relationOff" else k]
        q = updated(key, baseline, z[which], params)
        stale = original.adjust(key, baseline, z[first], params)
        np.testing.assert_allclose(q[~changed], stale[~changed], atol=1e-13, rtol=0)
        if k == "internal":
            np.testing.assert_allclose(
                q[~changed], controls["original"][~changed], atol=1e-8, rtol=0
            )
            q = np.where(changed, q, controls["original"])
        controls[k] = q
    mass = (abs(f - b) > 1e-12) * train.W[None, :, None]
    for k, q in controls.items():
        a = np.where(active, q, 0.0)
        pred[k] = b + (f - b) * a
        np.testing.assert_array_equal(pred[k][~active], b[~active])
        n, err = score.trial.prefix.audit(np.stack([a, pred[k]], -1), ctx[1], ctx[2])
        assert count == n and err < 1e-10
        audit[k] = {
            "prefixes": n,
            "error": err,
            "mean": float((a * mass).sum() / mass.sum()),
            "ignored": float(((a == 0) * mass).sum() / mass.sum()),
        }
    gap = abs(pred["internal"] - pred["original"])
    assert gap[~changed].max() == 0
    audit["updates"].update(
        earlyMax=float(gap[~changed].max()),
        laterMax=float(gap[changed].max()),
        changed=int((changed & (gap > 1e-8)).sum()),
    )
    return pred, audit


def report(replay, lock):
    raw, _, weights, _ = joint.verify(gate.cf.SOURCE)
    ref_path = train.PATH.with_name("rtm-autoresearch-2531-pooling.json")
    assert fit.centers.model.sha(ref_path) == stable.REFERENCE
    ref = json.loads(ref_path.read_text())
    ctx = joint.old.score.test.prepare(replay)
    baseline, models = original.material(stable.LOCK)
    table = load(lock, raw)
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
        for k in ("none", "full", "trace_mlp", "group", "original"):
            np.testing.assert_allclose(
                brier[k],
                ref["profiles"][name]["brier"]["internal" if k == "original" else k],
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
        "run": 2568,
        "train": stable.LOCK,
        "reads": lock,
        "reference": stable.REFERENCE,
        "profiles": profiles,
        "critical": critical,
        "rows": rows,
        "pass": joint.decide(rows, profiles),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    with redirect_stdout(sys.stderr):
        out = report(score.trial.prior.replay(), sys.argv[1])
    print(json.dumps(out, sort_keys=True, indent=2, allow_nan=False))
