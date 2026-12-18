"""R2718–2720. Separate the role of the starting values from learned response."""

import json
import sys
from contextlib import redirect_stdout

import numpy as np
import rtm_carry_online_current_pool_conditional_score as previous
import rtm_carry_online_current_pool_intercepts_fit as fit
import torch

gate = previous.gate
score = gate.score
REF = "3c2c8eb8b921b0bd2d157a44fdb949a631acd40916840d84d6fcf86264cb9042"
MAIN = ("direct", "constant", "relationOff", "aligned", "sameOnly", "full")


def verify(lock):
    assert fit.model.sha(fit.PATH) == lock
    raw, theta = previous.verify(fit.CONTROL)
    data = {"aligned": {"internal": (raw["internal"], theta["internal"])}}
    with (
        np.load(fit.PATH) as f,
        np.load(previous.train.data.PATH) as d,
        np.load(previous.old.prior.memory.PATH) as m,
    ):
        assert str(f["control"]) == fit.CONTROL and tuple(f["names"]) == fit.READ
        assert tuple(f["labels"]) == tuple(fit.INIT)
        np.testing.assert_array_equal(f["order"], fit.model.order().numpy())
        np.testing.assert_array_equal(f["ordinary"], [6, 0])
        for label in fit.INIT:
            prefix = label + "_"
            checks = f[prefix + "checks"]
            assert checks.shape == (6,) and np.max(abs(checks)) < 1e-8
            values = f[prefix + "scores"]
            assert values.shape == (4, 384, 9, 4, 4) and np.isfinite(values).all()
            rank = previous.train.data.rank
            rank.audit(np.moveaxis(values, 0, -1)[:, :, rank.T], m["flips"])
            data[label] = {}
            for k, s in zip(fit.READ, values, strict=True):
                key = k if k in fit.FIT else "internal"
                t = f[prefix + key + "_theta"]
                w = f[prefix + key]
                loss = f[prefix + key + "_loss"]
                u, v = fit.start(key, label)
                assert (
                    t.shape == v.shape and w.shape == u.shape and loss.shape == (256,)
                )
                assert all(np.isfinite(a).all() for a in (w, t, loss))
                if k in ("constant", "relationOff"):
                    assert not s.any()
                if k == "direct":
                    x = d["test_x"]
                    a = (x[..., 0, :] @ w[0]) * (x[..., 1, :] @ w[1])
                    z = a[..., ::2] - a[..., 1::2]
                    np.testing.assert_allclose(
                        z - z.mean(-1, keepdims=True), s, atol=1e-10, rtol=0
                    )
                data[label][k] = (s, t)
    return data


def stats(a, mask):
    w = mask * previous.train.W[None, :, None]
    mass = float(w.sum())
    if not mass:
        return {"mass": 0.0, "strength": None, "greater": None}
    return {
        "mass": mass,
        "strength": [float(np.average(x, weights=w)) for x in np.moveaxis(a, -1, 0)],
        "greater": float(np.average(a[..., 2] > a[..., 1], weights=w)),
    }


def forecasts(replay, ctx, stop, regimes, data):
    x, _, active, b, f = previous.baseline.prev.inputs(replay, ctx, stop)
    design = fit.previous.joint.traces.features(x, f - b, True)
    idx = (*np.indices(stop.shape), stop)
    r = regimes[idx]
    pair = fit.previous.inputs(b, f, r)
    direct = fit.previous.reg.split(b, f, r)
    z1 = pair[..., 1, 0]
    da, dc = np.moveaxis(pair[..., 1, 1:] - pair[..., 0, 1:], -1, 0)
    both = active & (abs(z1 * da) > 1e-12) & (abs((1 - z1) * dc) > 1e-12)
    pred = {k: direct[k] for k in ("full", "none", "sameOnly")}
    audit = {}
    for label, methods in data.items():
        for k, (s, t) in methods.items():
            key = label if label == "aligned" else label + "/" + k
            y, a = previous.predict(s[idx], t, design, pair)
            a = np.where(active[..., None], a, 0.0)
            pred[key] = np.where(active, y, b)
            n, err = score.trial.prefix.audit(a, ctx[1], ctx[2])
            assert n > 0 and err < 1e-10
            audit[key] = {
                "after": stats(a, active),
                "both": stats(a, both),
                "error": err,
            }
    for v in pred.values():
        np.testing.assert_array_equal(v[~active], b[~active])
        assert v.min() >= -1e-12 and v.max() <= 1 + 1e-12
    n, err = score.trial.prefix.audit(
        np.stack([*pred.values(), both], -1), ctx[1], ctx[2]
    )
    assert n > 0 and err < 1e-10
    return pred, {"prefixes": n, "error": err, "gates": audit}


def report(replay, lock):
    data = verify(lock)
    regimes = fit.previous.reg.load(fit.previous.SOURCE, True)
    ctx = previous.old.score.test.prepare(replay)
    early = ctx[4]["internal"]
    prepared = {
        name: forecasts(replay, ctx, stop, regimes, data)
        for name, stop in (("alarm", early), ("fourth", np.full_like(early, 3)))
    }
    ref = previous.reference("2712-conditional", REF)
    rows, samples, profiles = {}, {}, {}
    for name, (pred, audit) in prepared.items():
        loss, masks = score.trial.review.previous.risks(np.stack(list(pred.values())))
        risk = dict(zip(pred, loss, strict=True))
        brier = {k: float(v.mean()) for k, v in risk.items()}
        for key in ("aligned", "none", "sameOnly", "full"):
            np.testing.assert_allclose(
                brier[key],
                ref["profiles"][name]["brier"]["internal" if key == "aligned" else key],
                atol=1e-13,
                rtol=0,
            )
        protected = {}
        for label in fit.INIT:
            candidate = label + "/internal"
            protected[label] = {
                k: score.trial.compare(
                    risk["none"] - risk[candidate], masks[k], ctx[-1]
                )
                for k in score.PROTECT
            }
            for key in MAIN:
                other = (
                    key if key in ("aligned", "sameOnly", "full") else label + "/" + key
                )
                same = np.array_equal(pred[candidate], pred[other])
                for phase in score.TARGET:
                    r, draw = gate.cal.study.contrast(
                        risk[other] - risk[candidate], masks[phase], ctx[-1]
                    )
                    if same:
                        assert r["mean"] == 0 and not np.any(draw)
                    tag = f"{label}/{name}/{key}/{phase}"
                    rows[tag] = {**r, "identical": same}
                    samples[tag] = draw
        profiles[name] = {"audit": audit, "protected": protected, "brier": brier}
    assert len(rows) == 48 and len(ctx[-1]) == 20000
    critical = gate.cal.bounds(rows, samples)
    passed = {
        label: all(
            v["lower"] is not None and v["lower"] > 0
            for k, v in rows.items()
            if k.startswith(label + "/")
        )
        and all(
            v["mean"] >= 0
            for p in profiles.values()
            for v in p["protected"][label].values()
        )
        for label in fit.INIT
    }
    return {
        "run": 2720,
        "reference": REF,
        "train": lock,
        "critical": critical,
        "rows": rows,
        "profiles": profiles,
        "pass": passed,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    with redirect_stdout(sys.stderr):
        result = report(score.trial.prior.replay(), sys.argv[1])
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
