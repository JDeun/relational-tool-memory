"""R2443–2444. Score residual trust against fixed, calibrated and paired controls."""

import json
import sys
from contextlib import redirect_stdout

import numpy as np
import rtm_carry_online_current_trust_allocation as strat
import rtm_carry_online_current_trust_centered as fit
import torch

old = strat.old
model = fit.model


def verify(lock, ctx):
    assert model.sha(fit.PATH) == lock
    (x, g, d), dev, _ = fit.fit.load(fit.port.INPUT)
    train = fit.groups(x).numpy()
    test = fit.groups(dev).numpy()
    weight = np.broadcast_to(old.W[None, :, None], train.shape)
    g, d = g.numpy(), d.numpy()
    with np.load(fit.PATH) as f:
        assert str(f["input"]) == fit.port.INPUT and tuple(f["names"]) == old.fit.READ
        np.testing.assert_array_equal(f["pairs"], fit.paired().numpy())
        np.testing.assert_array_equal(f["ordinary"], [6, 0])
        for name in old.fit.FIT:
            assert f[name + "_error"] < 1e-12 and np.isfinite(f[name]).all()
            assert (
                f[name + "_loss"].shape == (256,)
                and np.isfinite(f[name + "_loss"]).all()
            )
        for name in ("checks", "train_checks"):
            assert f[name].shape == (6,) and abs(f[name]).max() < 1e-8
        raw, held = f["train_scores"], f["scores"]
        assert raw.shape == (6, 128, 9, 4) and held.shape == (6, 384, 9, 4)
        assert np.isfinite(raw).all() and np.isfinite(held).all()
        for key, r in (("train_scores", x), ("scores", dev)):
            scores = dict(zip(old.fit.READ, f[key], strict=True))
            assert not scores["relationOff"].any()
            u, v = r[..., 0, :].numpy(), r[..., 1, :].numpy()
            a, b = f["direct"]
            z = (u @ a) * (v @ b)
            h = z[..., ::2] - z[..., 1::2]
            np.testing.assert_allclose(
                scores["direct"], h[..., 3] - h.mean(-1), rtol=0, atol=1e-10
            )
            mlp = model.read(
                None, r.reshape(-1, 2, 8), torch.from_numpy(f["mlp"]), "mlp"
            )
            np.testing.assert_allclose(
                scores["mlp"], mlp.reshape(r.shape[:-2]).numpy(), atol=1e-10, rtol=0
            )
            with np.load(old.score.test.PATHS["0.8B"]) as ref:
                for name, kind in (("mixed", "mixed"), ("linearized", "internal")):
                    a, b = f[kind]
                    matrix = a @ ref["mixed"][3] @ b.T / ref["scale"]
                    np.testing.assert_allclose(
                        f[name + "_matrix"], matrix, rtol=0, atol=1e-10
                    )
                    np.testing.assert_allclose(
                        scores[name], ((u @ matrix) * v).sum(-1), rtol=0, atol=1e-10
                    )
        alpha = f["alpha"]
        assert alpha.shape == held.shape and alpha.min() >= 0 and alpha.max() <= 1
        base, optimal = f["base"], f["optimal"]
        np.testing.assert_array_equal(base, optimal.clip(0.1, 0.9))
        for k in range(8):
            mask = train == k
            w = weight[mask]
            c = np.clip((w @ (g[mask] + d[mask])) / (2 * (w @ d[mask])), 0, 1)
            np.testing.assert_allclose(optimal[k], c, rtol=0, atol=1e-12)
            center = np.tanh(raw[:, mask]) @ w / w.sum()
            np.testing.assert_allclose(f["centers"][:, k], center, rtol=0, atol=1e-12)
            expected = base[k] + 0.05 * (np.tanh(held[:, test == k]) - center[:, None])
            np.testing.assert_allclose(
                alpha[:, test == k], expected, rtol=0, atol=1e-12
            )
        old.data.rank.audit(np.moveaxis(alpha, 0, -1)[:, :, old.data.rank.T], ctx[2])
        new = dict(zip(old.fit.READ, alpha, strict=True))
        np.testing.assert_array_equal(new["relationOff"], base[test])
        return new, optimal[test]


def report(replay, lock):
    ctx = old.score.test.prepare(replay)
    new, optimal = verify(lock, ctx)
    path = fit.PATH.with_name("rtm-autoresearch-2432-isotonic.json")
    assert model.sha(path) == strat.CAL
    ref = json.loads(path.read_text())
    j, wrong, prior = strat.iso.policies(ctx, ref["source"])
    alpha = {
        ("cal_internal" if k == "internal" else "half" if k == "relationOff" else k): v
        for k, v in prior.items()
    }
    alpha["optimal"] = optimal
    for k, v in new.items():
        alpha[k if k in ("internal", "relationOff") else "paired_" + k] = v
    base_ref = fit.PATH.with_name("rtm-autoresearch-2408-rank.json")
    assert model.sha(base_ref) == old.sweep.REF
    base = json.loads(base_ref.read_text())["profiles"]
    early = ctx[4]["internal"]
    profiles = {}
    for name, stop in (("alarm", early), ("fourth", np.full_like(early, 3))):
        idx = (*np.indices(stop.shape), stop)
        p = old.evaluate(replay, ctx, stop, (j, wrong, alpha), base[name])
        for k, v in ref["profiles"][name]["brier"].items():
            mapped = {"internal": "cal_internal", "relationOff": "half"}.get(k, k)
            assert abs(p["brier"][mapped] - v) < 1e-13
        for k, r in p["gains"].items():
            r["changed"] = old.mean(abs(alpha["internal"][idx] - alpha[k][idx]) >= 0.01)
        b, q = replay[:2]
        full, _ = old.prior.memory.apply(b, q, ctx[1], stop, j[idx])
        method = old.trial.review.previous
        y = method.score.prior.prev.source.direct.load()[3].reshape(384, 1, 64)
        masks = method.risks(b[None])[1]
        effects = {}

        def compare(delta, masks=masks):
            return {
                phase: old.trial.compare(delta, masks[phase], ctx[-1])
                for phase in old.prior.dev.PHASES
            }

        for k in new:
            a = new[k][idx]
            actual, avg, _, _ = strat.losses(b, full, y, a, stop, wrong[idx])
            effects[k] = strat.reduce(avg - actual)
        p["assignment"] = {k: compare(v) for k, v in effects.items()}
        p["overDirectAssignment"] = compare(effects["internal"] - effects["direct"])
        p["checks"] = old.prior.prev.gates(p["gains"], p["protected"])
        p["checks"]["assignment"] = p["assignment"]["internal"]["all"]["bounds"][0] > 0
        p["pass"] = all(p["checks"].values())
        profiles[name] = p
    return {
        "run": 2444,
        "source": lock,
        "reference": strat.CAL,
        "draws": len(ctx[-1]),
        "profiles": profiles,
        "pass": all(p["pass"] for p in profiles.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    with redirect_stdout(sys.stderr):
        out = report(old.trial.prior.replay(), sys.argv[1])
    print(json.dumps(out, sort_keys=True, indent=2, allow_nan=False))
