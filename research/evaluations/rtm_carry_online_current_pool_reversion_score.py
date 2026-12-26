"""R2795–2796. Compare learned recovery strength under fixed verification timing."""

import json
import sys
from contextlib import redirect_stdout

import numpy as np
import rtm_carry_online_current_pool_reference_score as prev
import rtm_carry_online_current_pool_reversion_fit as fit
import torch

policy = prev.policy
score = prev.score
PREV = "af51e394d2396ff14f7a8abf6abe0e399775e69590d6d4f8c30d2d35751df400"
DIRECTION = "37c085f1709720bf3bbded7fe61e813ca0180db13a091d6b8a1c9fd89ca3271a"
MAIN = (
    *fit.READ[1:],
    "constant",
    "half",
    "return",
    "full",
    "none",
    "separate",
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


def predictions(replay, ctx, stop, stats, pooled, weights):
    earlier, methods, common, constant = weights
    idx = (*np.indices(stop.shape), stop)
    columns, _, active, b, f = policy.baseline.prev.inputs(replay, ctx, stop)
    s = stats[idx]
    assert not s[~active].any()
    direct, x, delta = fit.features(columns, b, f, s, pooled[idx])
    z0, h0, z1, h1 = np.moveaxis(s[..., 0, :], -1, 0)
    expected = z1 * fit.paths.prior.ratio(h0, z0) - h1
    np.testing.assert_allclose(delta, expected, atol=1e-13, rtol=0)
    pred = {k: direct[k] for k in ("return", "full", "none", "separate")}
    pred["half"] = f + 0.5 * delta
    pred["constant"] = f + float(torch.from_numpy(constant).sigmoid().item()) * delta
    pair = fit.ref.base.inputs(b, f, pooled[idx])
    # Only the original fourteen features enter R2760.
    prior, _ = prev.estimate(earlier[0][idx], earlier[1], x[..., :14], pair)
    pred["previous"] = np.where(active, prior, b)
    strengths = {}
    enabled = active & (abs(delta) > 1e-12)
    mass = enabled * fit.train.W[None, :, None]
    assert mass.sum() > 0
    for k, (v, t) in methods.items():
        signal = v[idx]
        p = fit.strength(*(torch.from_numpy(u) for u in (signal, t, common, x))).numpy()
        logits = x @ common + np.einsum("...i,ij,...lj->...l", signal, t, x)
        np.testing.assert_allclose(p, 1 / (1 + np.exp(-logits)), rtol=0, atol=1e-12)
        if k == "relationOff":
            np.testing.assert_allclose(
                p, 1 / (1 + np.exp(-(x @ common))), rtol=0, atol=1e-12
            )
        pred[k] = f + p * delta
        assert (abs(pred[k] - f) <= z1 + 1e-12).all()
        np.testing.assert_array_equal(pred[k][z1 == 0], f[z1 == 0])
        n, err = score.trial.prefix.audit(np.where(active, p, 0), ctx[1], ctx[2])
        assert n > 0 and err < 1e-10
        strengths[k] = float(np.average(p, weights=mass))
    assert set(pred) == {"internal", *MAIN}
    for v in pred.values():
        np.testing.assert_array_equal(v[~active], b[~active])
        assert np.isfinite(v).all() and v.min() >= -1e-11 and v.max() <= 1 + 1e-11
    count, err = score.trial.prefix.audit(
        np.stack(list(pred.values()), -1), ctx[1], ctx[2]
    )
    assert count > 0 and err < 1e-10
    return pred, {
        "prefixes": count,
        "error": err,
        "meanUndo": strengths,
        "mass": float(mass.sum()),
    }


def report(replay, lock):
    weights = verify(lock)
    stats, pooled = fit.paths.load("dev", fit.DEV)
    old = policy.reference("2788-direction", DIRECTION)
    ref = policy.reference(
        "2764-reference",
        "62a499e8a9da37470d7d791e0efbab9bac7e4ff53de0ce0d14eaf1bcdda18f47",
    )
    ctx = policy.old.score.test.prepare(replay)
    early = ctx[4]["internal"]
    rows, samples, profiles = {}, {}, {}
    for name, stop in (("alarm", early), ("fourth", np.full_like(early, 3))):
        pred, audit = predictions(replay, ctx, stop, stats, pooled, weights)
        loss, masks = score.trial.review.previous.risks(np.stack(list(pred.values())))
        risk = dict(zip(pred, loss, strict=True))
        brier = {k: float(v.mean()) for k, v in risk.items()}
        assert (
            abs(brier["previous"] - ref["profiles"][name]["brier"]["internal"]) < 1e-13
        )
        for phase in ("all", *score.PROTECT):
            for k in ("return", "none", "full", "separate"):
                assert (
                    abs(
                        risk[k][masks[phase]].mean()
                        - old["profiles"][name]["loss"][phase][k]
                    )
                    < 1e-13
                )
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
        "run": 2796,
        "train": lock,
        "direction": DIRECTION,
        "previous": PREV,
        **policy.gate.finish(rows, samples, profiles, 48),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    with redirect_stdout(sys.stderr):
        output = report(score.trial.prior.replay(), sys.argv[1])
    print(json.dumps(output, sort_keys=True, indent=2, allow_nan=False))
