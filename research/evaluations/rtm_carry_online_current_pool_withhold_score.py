"""R2805–2808. Evaluate reversible withholding with no extra observations."""

import json
import sys
from contextlib import redirect_stdout

import numpy as np
import rtm_carry_online_current_pool_reference_score as prev
import rtm_carry_online_current_pool_reversion_score as last
import rtm_carry_online_current_pool_withhold_fit as fit
import torch

policy = prev.policy
score = prev.score
PREV = "af51e394d2396ff14f7a8abf6abe0e399775e69590d6d4f8c30d2d35751df400"
SOURCE = "63ea82f5d7014c5bdf7be18b4c33d829d2458e968be1bc1a59ad026918598de4"
MAIN = (
    *fit.READ[1:],
    "constant",
    "mass",
    "possible",
    "full",
    "none",
    "bounded",
    "previous",
)


def verify(lock):
    assert fit.model.sha(fit.PATH) == lock
    earlier = prev.verify(PREV)["internal"]
    with np.load(fit.train.data.PATH) as d:
        x = d["test_x"]
    with np.load(fit.ref.PATH) as d:
        refs = d["refs"]
    with np.load(policy.old.score.test.PATHS["0.8B"]) as f:
        kernel, scale = f["mixed"], float(f["scale"])
    with np.load(fit.PATH) as f:
        assert (
            tuple(f["names"]) == fit.READ
            and str(f["input"]) == fit.train.old.SOURCE
            and str(f["stats"]) == fit.TRAIN
        )
        np.testing.assert_array_equal(f["order"], fit.model.order().numpy())
        np.testing.assert_array_equal(f["refs"], refs)
        np.testing.assert_array_equal(f["ordinary"], [6, 0])
        assert f["checks"].shape == (6,) and abs(f["checks"]).max() < 1e-8
        raw, anchors = f["scores"], f["ref_scores"]
        assert raw.shape == (6, 384, 9, 4, 4) and anchors.shape == (6, 2, 4, 4)
        assert np.isfinite(raw).all() and np.isfinite(anchors).all()
        assert not raw[-1].any() and not anchors[-1].any()
        for k in fit.ALL:
            a = f[k + "_theta"]
            loss = f[k + "_loss"]
            assert a.shape == ({"common": (20,), "constant": (1,)}.get(k, (4, 20)))
            assert (
                loss.shape == (256,)
                and np.isfinite(a).all()
                and np.isfinite(loss).all()
            )
        methods = {}
        for k, r, c in zip(fit.READ, raw, anchors, strict=True):
            key = "internal" if k == "relationOff" else k
            if key != "internal":
                for v, s in ((refs, c), (x, r)):
                    np.testing.assert_allclose(
                        prev.reconstruct(v, key, f[key], kernel, scale),
                        s,
                        rtol=0,
                        atol=1e-10,
                    )
            z = np.tanh(r) - np.tanh(c)[x[..., 1, 3].astype(int), np.arange(4)]
            methods[k] = (z, f[key + "_theta"])
        with np.load(policy.old.prior.memory.PATH) as m:
            rank = policy.train.data.rank
            rank.audit(
                np.stack([v[0] for v in methods.values()], -1)[:, :, rank.T], m["flips"]
            )
        return earlier, methods, f["common_theta"], f["constant_theta"]


def choice(z, s):
    safe = np.where((z > 0) & (z < 1), z, 0.5)
    v = np.clip(0.5 + 0.25 * (np.log(safe) - np.log1p(-safe)) + s, 0, 1)
    return np.where(z <= 0, 0, np.where(z >= 1, 1, v))


def actions(a, relevant, weights):
    total = float((weights * relevant).sum())
    assert total > 0
    stopped = relevant & (a == 1)
    was_stopped = np.maximum.accumulate(stopped, axis=-1)
    used_again = (was_stopped & relevant & (a < 1)).any(-1)
    fully = (was_stopped & relevant & (a == 0)).any(-1)
    hit = stopped.any(-1)
    assert np.all(fully <= used_again) and np.all(used_again <= hit)

    def frac(mask):
        return float((weights * mask * relevant).sum() / total)

    return {
        "weightedDecisions": total,
        "held": frac(stopped),
        "adjusted": frac((a > 0) & (a < 1)),
        "fullyUsed": frac(a == 0),
        "weightedHeldPaths": float((weights[..., 0] * hit).sum()),
        "weightedResumedPaths": float((weights[..., 0] * used_again).sum()),
        "weightedFullyResumedPaths": float((weights[..., 0] * fully).sum()),
    }


def predictions(replay, ctx, stop, stats, pooled, weights, old):
    _, methods, common, constant = weights
    idx = (*np.indices(stop.shape), stop)
    columns, _, active, b, f = policy.baseline.prev.inputs(replay, ctx, stop)
    last_pred, _ = last.predictions(replay, ctx, stop, stats, pooled, old)
    s = stats[idx]
    _, x, _ = fit.prior.features(columns, b, f, s, pooled[idx])
    z = x[..., 15]
    np.testing.assert_array_equal(x[..., 8], f - b)
    np.testing.assert_array_equal(z, s[..., 0, 2])
    assert z.min() >= 0 and z.max() <= 1 + 1e-12 and not z[~active].any()
    z = z.clip(0, 1)
    pred = {
        "full": f,
        "none": b,
        "bounded": last_pred["internal"],
        "previous": last_pred["previous"],
    }
    choices = {
        "constant": choice(z, float(constant.item())),
        "mass": z,
        "possible": (z > 0).astype(float),
    }
    for k, (v, t) in methods.items():
        signal = v[idx]
        p = fit.strength(*(torch.from_numpy(u) for u in (signal, t, common, x))).numpy()
        off = x @ common + np.einsum("...i,ij,...lj->...l", signal, t, x)
        np.testing.assert_allclose(p, choice(z, off), rtol=0, atol=1e-12)
        if k == "relationOff":
            np.testing.assert_allclose(p, choice(z, x @ common), rtol=0, atol=1e-12)
        choices[k] = p
    profiles = {}
    for k, p in choices.items():
        assert (
            np.isfinite(p).all()
            and p.min() >= 0
            and p.max() <= 1
            and not p[z == 0].any()
        )
        v = np.where(p == 1, b, f + p * (b - f))
        np.testing.assert_allclose(v, (1 - p) * f + p * b, atol=1e-13, rtol=0)
        np.testing.assert_array_equal(v[p == 1], b[p == 1])
        np.testing.assert_array_equal(v[p == 0], f[p == 0])
        pred[k] = v
        profiles[k] = actions(
            p, active & (abs(f - b) > 1e-12), fit.train.W[None, :, None]
        )
    assert set(pred) == {"internal", *MAIN}
    for v in pred.values():
        np.testing.assert_array_equal(v[~active], b[~active])
        assert np.isfinite(v).all() and v.min() >= -1e-11 and v.max() <= 1 + 1e-11
    count, err = score.trial.prefix.audit(
        np.stack([*pred.values(), *choices.values()], -1), ctx[1], ctx[2]
    )
    assert count > 0 and err < 1e-10
    return pred, {"prefixes": count, "error": err, "actions": profiles}


def report(replay, lock):
    weights = verify(lock)
    stats, pooled = fit.prior.paths.load("dev", fit.DEV)
    ref = policy.reference("2796-reversion", SOURCE)
    old = last.verify(ref["train"])
    ctx = policy.old.score.test.prepare(replay)
    early = ctx[4]["internal"]
    rows, samples, profiles = {}, {}, {}
    for name, stop in (("alarm", early), ("fourth", np.full_like(early, 3))):
        pred, audit = predictions(replay, ctx, stop, stats, pooled, weights, old)
        loss, masks = score.trial.review.previous.risks(np.stack(list(pred.values())))
        risk = dict(zip(pred, loss, strict=True))
        brier = {k: float(v.mean()) for k, v in risk.items()}
        for k in ("bounded", "previous", "full", "none"):
            key = "internal" if k == "bounded" else k
            assert abs(brier[k] - ref["profiles"][name]["brier"][key]) < 1e-13
        protected = {
            k: score.trial.compare(risk["none"] - risk["internal"], masks[k], ctx[-1])
            for k in score.PROTECT
        }
        profiles[name] = {"audit": audit, "protected": protected, "brier": brier}
        for k in MAIN:
            same = np.array_equal(pred["internal"], pred[k])
            for phase in score.TARGET:
                r, draw = policy.gate.cal.study.contrast(
                    risk[k] - risk["internal"], masks[phase], ctx[-1]
                )
                tag = f"{name}/{k}/{phase}"
                rows[tag] = {**r, "identical": same}
                samples[tag] = draw
    return {
        "run": 2808,
        "train": lock,
        "source": SOURCE,
        "previous": PREV,
        **policy.gate.finish(rows, samples, profiles, 48),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    with redirect_stdout(sys.stderr):
        output = report(score.trial.prior.replay(), sys.argv[1])
    print(json.dumps(output, sort_keys=True, indent=2, allow_nan=False))
