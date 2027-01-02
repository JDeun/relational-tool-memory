"""R2509–2512. Select individual vs pooled evidence using observable recovery mass."""

import json
import sys
from contextlib import redirect_stdout

import numpy as np
import rtm_carry_online_current_trust_centers as centers
import rtm_carry_online_current_trust_crossfit as cf
import torch

joint = cf.joint
train = cf.train
prev = cf.prev
score = cf.score
MAIN = (
    *centers.READ[1:],
    "individual",
    "pooled",
    "reverse",
    "relationOff",
    "full",
    "trace_mlp",
)


def load(lock, ctx):
    sha = centers.model.sha
    assert sha(centers.Z) == centers.Z_HASH and sha(centers.PATH) == lock
    with np.load(centers.PATH) as d:
        assert str(d["source"]) == cf.SOURCE and tuple(d["names"]) == centers.READ
        np.testing.assert_array_equal(d["ordinary"], [6, 0])
        assert d["diff"] < 1e-8 and abs(d["checks"]).max() < 1e-8
        mean = np.tanh(d["scores"]).mean((1, 3))
        ref = np.einsum("api,p->ai", mean, train.W)
        np.testing.assert_allclose(d["centers"], ref, atol=1e-12, rtol=0)
        c = dict(zip(centers.READ, d["centers"], strict=True))
    with np.load(centers.Z) as d:
        z = d["test_x"][..., 1, 1]
    assert z.shape == (384, 9, 64) and z.min() >= 0 and z.max() <= 1
    count, error = score.trial.prefix.audit(z, ctx[1], ctx[2])
    assert count > 0 and error < 1e-10
    assert sha(train.data.old.data.PATH) == train.data.old.SOURCE
    with np.load(train.data.old.data.PATH) as f:
        np.testing.assert_allclose(
            np.take_along_axis(z, ctx[1][:, None, :], axis=-1),
            f["test_x"][..., 1, 1],
            rtol=0,
            atol=1e-12,
        )
    return z, c, {"prefixes": count, "error": error}


def gate(z, individual, pooled, t, features, active):
    # The interpolation commutes with the linear projection, before the sigmoid.
    common = t[0] + pooled @ t[1:]
    diff = (individual - pooled) @ t[1:]
    h = common + z[..., None] * diff[..., None, :]
    return np.where(active, 1 / (1 + np.exp(-np.sum(h * features, axis=-1))), 0.0)


def forecasts(replay, ctx, stop, raw, theta, weights, z, c):
    data = prev.inputs(replay, ctx, stop)
    x, _, active, b, f = data
    features = prev.fit.features(x, f - b, True)
    out, audit = prev.forecasts(data, ctx, {"trace_mlp": weights["trace_mlp"]})
    idx = (*np.indices(stop.shape), stop)
    measure = (abs(f - b) > 1e-12) * train.W[None, :, None]
    for k in (*centers.READ, "individual", "pooled", "reverse", "relationOff"):
        src = k if k in centers.READ else "internal"
        t = theta.get(src, theta["internal"])
        v = np.tanh(raw[src][idx])
        m = c[src]
        if k == "relationOff":
            v, m = np.zeros_like(v), np.zeros_like(m)
        freq = {
            "individual": np.ones_like(z),
            "pooled": np.zeros_like(z),
            "reverse": 1 - z,
        }.get(k, z)
        a = gate(freq, v, m, t, features, active)
        if k in ("individual", "relationOff"):
            original = joint.predict(
                raw[src if k == "individual" else k][idx], t, features
            )
            np.testing.assert_allclose(
                a, np.where(active, original, 0.0), rtol=0, atol=1e-12
            )
        out[k] = b + (f - b) * a
        np.testing.assert_array_equal(out[k][~active], b[~active])
        count, error = score.trial.prefix.audit(
            np.stack([a, out[k]], -1), ctx[1], ctx[2]
        )
        assert count > 0 and error < 1e-10
        audit[k] = {
            "error": error,
            "prefixes": count,
            "mean": float(np.sum(a * measure) / measure.sum()),
        }
    return out, audit


def report(replay, lock):
    raw, theta, weights, _ = joint.verify(cf.SOURCE)
    ref_path = train.PATH.with_name("rtm-autoresearch-2494-joint.json")
    assert centers.model.sha(ref_path) == cf.REF
    ref = json.loads(ref_path.read_text())
    ctx = joint.old.score.test.prepare(replay)
    z, c, trace = load(lock, ctx)
    early = ctx[4]["internal"]
    rows = {}
    samples = []
    profiles = {}
    for name, stop in (("alarm", early), ("fourth", np.full_like(early, 3))):
        pred, audit = forecasts(replay, ctx, stop, raw, theta, weights, z, c)
        loss, masks = score.trial.review.previous.risks(np.stack(list(pred.values())))
        risk = dict(zip(pred, loss, strict=True))
        brier = {k: float(v.mean()) for k, v in risk.items()}
        for k in ("none", "full", "trace_mlp", "individual", "relationOff"):
            np.testing.assert_allclose(
                brier[k],
                ref["profiles"][name]["brier"]["internal" if k == "individual" else k],
                rtol=0,
                atol=1e-13,
            )
        protected = {
            k: score.trial.compare(risk["none"] - risk["internal"], masks[k], ctx[-1])
            for k in score.PROTECT
        }
        profiles[name] = {"audit": audit, "protected": protected, "brier": brier}
        for key in MAIN:
            for phase in score.TARGET:
                r, draw = cf.study.contrast(
                    risk[key] - risk["internal"], masks[phase], ctx[-1]
                )
                rows[f"{name}/{key}/{phase}"] = r
                samples.append(draw)
    assert len(ctx[-1]) == 20000
    critical, lower = cf.study.simultaneous(
        np.array([r["mean"] for r in rows.values()]), np.column_stack(samples)
    )
    for i, r in enumerate(rows.values()):
        r["lower"] = None if lower is None else float(lower[i])
    return {
        "run": 2512,
        "train": lock,
        "reference": cf.REF,
        "z": trace,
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
