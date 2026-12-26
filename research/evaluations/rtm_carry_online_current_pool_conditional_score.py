"""R2710–2712. Evaluate a three-strength RTM and its matched counterparts."""

import json
import sys
from contextlib import redirect_stdout

import numpy as np
import rtm_carry_online_current_pool_conditional_fit as fit
import rtm_carry_online_current_trust_joint_score as baseline
import torch

gate = fit.reg.gate
score = gate.score
train = fit.train
old = baseline.old
REF = "d6362f2b5438067a5bba6acab25d9d8df3f53551922b3480bb69240434e8edf6"
ORIGINAL = "35f256c316a41a02c73a4baa626785142bf4ee6ca36ccfe12e02f2707c363a75"
MAIN = (*fit.READ[1:], "original", "sameOnly", "massOnly", "full", "none")


def verify(lock):
    model = fit.model
    assert model.sha(fit.PATH) == lock
    with np.load(fit.PATH) as f, np.load(train.data.PATH) as d:
        assert str(f["source"]) == fit.SOURCE
        assert str(f["input"]) == old.SOURCE and tuple(f["names"]) == fit.READ
        np.testing.assert_array_equal(f["order"], model.order().numpy())
        np.testing.assert_array_equal(f["ordinary"], [6, 0])
        np.testing.assert_array_equal(f["ids"], model.net.base.IDS)
        assert (
            f["checks"].shape == (2, 6)
            and abs(f["checks"]).max() < 1e-8
            and (f["scales"] > 0).all()
        )
        data = f["scores"]
        assert data.shape == (11, 384, 9, 4, 4) and np.isfinite(data).all()
        raw = dict(zip(fit.READ, data, strict=True))
        assert not any(
            raw[k].any() for k in ("constant", "relationOff", "experienceOff")
        )
        x = d["test_x"]
        with np.load(old.prior.memory.PATH) as m:
            train.data.rank.audit(
                np.moveaxis(data, 0, -1)[:, :, train.data.rank.T], m["flips"]
            )
        theta = {}
        for k in fit.FIT:
            initial, start = fit.initialize(k)
            t = f[k + "_theta"]
            loss = f[k + "_loss"]
            assert loss.shape == (256,) and np.isfinite(loss).all()
            assert t.shape == start.shape and np.isfinite(t).all()
            assert f[k].shape == initial.shape and np.isfinite(f[k]).all()
            theta[k] = t
        for k in fit.joint.WIDTH:
            a, b, c, e = np.split(f[k], np.array([16, 17, 21]) * fit.joint.WIDTH[k])
            hidden = np.tanh(x.reshape(-1, 16) @ a.reshape(16, -1) + b)
            s = hidden @ c.reshape(-1, 4) + e
            np.testing.assert_allclose(
                raw[k].reshape(-1, 4), s - s.mean(-1, keepdims=True), rtol=0, atol=1e-10
            )
        ref = old.score.test
        assert model.sha(ref.PATHS["0.8B"]) == ref.LOCKS[0]
        with np.load(ref.PATHS["0.8B"]) as r:
            assert float(r["scale"]) == f["scales"][0]
            for k in ("direct", "mixed", "linearized"):
                a, b = f["internal" if k == "linearized" else k]
                u, v = x[..., 0, :] @ a, x[..., 1, :] @ b
                if k == "direct":
                    h = u * v
                    z = h[..., ::2] - h[..., 1::2]
                    z = z - z.mean(-1, keepdims=True)
                else:
                    z = np.einsum("...i,kij,...j->...k", u, r["mixed"], v) / r["scale"]
                np.testing.assert_allclose(raw[k], z, rtol=0, atol=1e-10)
    return raw, theta


def predict(raw, theta, design, pair):
    # Recompute both the three sigmoid gates and the marginalization independently.
    a = np.stack([baseline.predict(raw, t, design) for t in theta], -1)
    z, u, v = np.moveaxis(
        pair[..., 0, :] + a * (pair[..., 1, :] - pair[..., 0, :]), -1, 0
    )
    pred = z * u + (1 - z) * v
    s = fit.strength(*(torch.from_numpy(x) for x in (raw, theta, design)))
    check = fit.blend(torch.from_numpy(pair), s)
    np.testing.assert_allclose(s.numpy(), a, atol=1e-12, rtol=0)
    np.testing.assert_allclose(pred, check.numpy(), atol=1e-12, rtol=0)
    return pred, a


def outputs(ctx, stop, inputs, data, raw, theta, original):
    x, _, active, b, f = inputs
    design = fit.joint.traces.features(x, f - b, True)
    idx = (*np.indices(stop.shape), stop)
    features = data[idx]
    assert not features[~active].any()
    pair = fit.inputs(b, f, features)
    direct = fit.reg.split(b, f, features)
    pred = {k: direct[k] for k in ("none", "full", "sameOnly", "massOnly")}
    prior = baseline.predict(original[0][idx], original[1], design)
    pred["original"] = b + prior * (f - b)
    audit = {}
    mass = active * train.W[None, :, None]
    for k, v in raw.items():
        p, a = predict(v[idx], theta.get(k, theta["internal"]), design, pair)
        pred[k] = np.where(active, p, b)
        a = np.where(active[..., None], a, 0)
        n, err = score.trial.prefix.audit(a, ctx[1], ctx[2])
        assert n > 0 and err < 1e-10
        audit[k] = {
            "error": err,
            "prefixes": n,
            "strength": [
                float(np.average(r, weights=mass)) for r in np.moveaxis(a, -1, 0)
            ],
        }
    assert set(pred) == {"internal", *MAIN} and len(MAIN) == 15
    np.testing.assert_array_equal(pred["relationOff"], pred["experienceOff"])
    for v in pred.values():
        np.testing.assert_array_equal(v[~active], b[~active])
        assert v.min() >= -1e-12 and v.max() <= 1 + 1e-12
    n, err = score.trial.prefix.audit(np.stack(list(pred.values()), -1), ctx[1], ctx[2])
    assert n > 0 and err < 1e-10
    return pred, {"prefixes": n, "error": err, "gates": audit}


def reference(n, lock):
    path = fit.PATH.with_name(f"rtm-autoresearch-{n}.json")
    assert fit.model.sha(path) == lock
    return json.loads(path.read_text())


def report(replay, lock):
    raw, theta = verify(lock)
    ref = reference("2703-regimes", REF)
    first = reference("2494-joint", ORIGINAL)
    assert fit.model.sha(fit.joint.PATH) == first["train"]
    with np.load(fit.joint.PATH) as f:
        assert f["names"][0] == "internal"
        original = f["scores"][0], f["internal_theta"]
    data = fit.reg.load(fit.SOURCE, True)
    ctx = old.score.test.prepare(replay)
    early = ctx[4]["internal"]
    rows, samples, profiles = {}, {}, {}
    for name, stop in (("alarm", early), ("fourth", np.full_like(early, 3))):
        inputs = baseline.prev.inputs(replay, ctx, stop)
        pred, audit = outputs(ctx, stop, inputs, data, raw, theta, original)
        loss, masks = score.trial.review.previous.risks(np.stack(list(pred.values())))
        risk = dict(zip(pred, loss, strict=True))
        brier = {k: float(v.mean()) for k, v in risk.items()}
        np.testing.assert_allclose(
            brier["original"],
            first["profiles"][name]["brier"]["internal"],
            atol=1e-13,
            rtol=0,
        )
        for k in ("none", "full", "sameOnly", "massOnly"):
            for phase in ("all", *score.PROTECT):
                np.testing.assert_allclose(
                    risk[k][masks[phase]].mean(),
                    ref["profiles"][name]["parts"][phase]["loss"][k],
                    atol=1e-13,
                    rtol=0,
                )
        protected = {
            k: score.trial.compare(risk["none"] - risk["internal"], masks[k], ctx[-1])
            for k in score.PROTECT
        }
        profiles[name] = {"audit": audit, "protected": protected, "brier": brier}
        for key in MAIN:
            identical = np.array_equal(pred[key], pred["internal"])
            for phase in score.TARGET:
                r, draw = gate.cal.study.contrast(
                    risk[key] - risk["internal"], masks[phase], ctx[-1]
                )
                if identical:
                    assert r["mean"] == 0 and not np.any(draw)
                tag = f"{name}/{key}/{phase}"
                rows[tag] = {**r, "identical": identical}
                samples[tag] = draw
    return {
        "run": 2712,
        "original": ORIGINAL,
        "reference": REF,
        "train": lock,
        **gate.finish(rows, samples, profiles, 60),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    with redirect_stdout(sys.stderr):
        result = report(score.trial.prior.replay(), sys.argv[1])
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
