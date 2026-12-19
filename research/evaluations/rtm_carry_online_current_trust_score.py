"""R2416–2418. Compare how much to use the very same response."""

import json
import sys
from contextlib import redirect_stdout

import numpy as np
import rtm_carry_online_current_rank_sweep as sweep
import rtm_carry_online_current_trust_fit as fit
import torch

data = fit.data
score = data.score
prior = score.previous
trial = prior.trial
model = data.model
W = score.test.W
SOURCE = "81123ce1a680121c7e26a32f890744a5281becc10dfc07ed66eca166fcbd6d9a"


def verified(lock, ctx):
    assert model.sha(fit.PATH) == lock
    _, dev, constants = fit.load(SOURCE)
    with np.load(fit.PATH) as f, np.load(data.PATH) as src:
        assert str(f["source"]) == SOURCE and tuple(f["names"]) == fit.READ
        np.testing.assert_array_equal(f["order"], model.order().numpy())
        np.testing.assert_array_equal(f["ordinary"], [6, 0])
        np.testing.assert_allclose(f["constants"], constants, rtol=0, atol=1e-12)
        assert f["checks"].shape == (6,) and abs(f["checks"]).max() < 1e-8
        raw = f["scores"]
        assert raw.shape == (6, 384, 9, 4) and np.isfinite(raw).all()
        data.rank.audit(np.moveaxis(raw, 0, -1)[:, :, data.rank.T], ctx[2])
        x, y = dev.numpy()[..., 0, :], dev.numpy()[..., 1, :]
        wrong = y[..., 3]
        j = src["test_j"]
        np.testing.assert_array_equal(wrong, (ctx[2][..., None] >> j) & 1)
        with np.load(prior.memory.PATH) as mem:
            for t in range(4):
                chosen = prior.choices(mem["grid"], np.full_like(j[..., 0], t), {})
                np.testing.assert_array_equal(j[..., t], chosen["updated"])
        with np.load(score.test.PATHS["0.8B"]) as ref:
            assert model.sha(score.test.PATHS["0.8B"]) == score.test.LOCKS[0]
            for k, w in (("mixed", "mixed"), ("linearized", "internal")):
                a, b = f[w]
                matrix = a @ ref["mixed"][3] @ b.T / ref["scale"]
                np.testing.assert_allclose(f[k + "_matrix"], matrix, atol=1e-10, rtol=0)
                np.testing.assert_allclose(
                    raw[fit.READ.index(k)],
                    ((x @ matrix) * y).sum(-1),
                    atol=1e-10,
                    rtol=0,
                )
        for k in fit.FIT:
            assert (
                np.isfinite(f[k]).all()
                and np.isfinite(f[k + "_loss"]).all()
                and f[k + "_loss"].shape == (256,)
            )
        a, b = f["direct"]
        v = (x @ a) * (y @ b)
        d = v[..., ::2] - v[..., 1::2]
        np.testing.assert_allclose(
            raw[fit.READ.index("direct")], d[..., 3] - d.mean(-1), atol=1e-10, rtol=0
        )
        m = model.read(None, dev.reshape(-1, 2, 8), torch.from_numpy(f["mlp"]), "mlp")
        np.testing.assert_allclose(
            raw[fit.READ.index("mlp")], m.reshape(j.shape).numpy(), atol=1e-10, rtol=0
        )
    alpha = dict(
        zip(fit.READ, (2 * torch.from_numpy(raw)).sigmoid().numpy(), strict=True)
    )
    assert (alpha["relationOff"] == 0.5).all()
    alpha.update(
        none=np.zeros_like(wrong),
        full=np.ones_like(wrong),
        constant=np.full_like(wrong, constants[0]),
        conditional=constants[1:][wrong.astype(int)],
    )
    return j, wrong, alpha


def mean(a):
    return float((a @ W).mean())


def evaluate(replay, ctx, stop, inputs, ref):
    base, q = replay[:2]
    h, p = np.indices(stop.shape)
    j, wrong, alpha = inputs
    idx = (h, p, stop)
    chosen = j[idx]
    error = wrong[idx]
    full, when = prior.memory.apply(base, q, ctx[1], stop, chosen)
    y = trial.review.previous.score.prior.prev.source.direct.load()[3].reshape(
        384, 1, 64
    )
    g, d = data.values(base, full, y, when)
    estimates = {}
    audit = {}
    seen = np.arange(64) >= when[..., None] + 2
    for k, values in alpha.items():
        a = values[idx]
        pred = base + a[..., None] * (full - base)
        np.testing.assert_array_equal(pred[~seen], base[~seen])
        v = ((base - y) ** 2 - (pred - y) ** 2).sum(-1)
        np.testing.assert_allclose(v, a * g + a * (1 - a) * d, atol=1e-12, rtol=0)
        vis = np.where(seen, a[..., None], 0.0)
        count, err = trial.prefix.audit(np.stack([vis, pred], -1), ctx[1], ctx[2])
        assert count > 0 and err < 1e-10
        estimates[k] = pred
        audit[k] = {
            "prefixes": count,
            "maxError": err,
            "changed": mean(abs(a - 0.5) >= 0.05),
            "mean": mean(a),
            "ifCorrect": mean(a * (1 - error)) / mean(1 - error),
            "ifWrong": mean(a * error) / mean(error),
        }
    loss, masks = trial.review.previous.risks(np.stack(list(estimates.values())))
    risk = dict(zip(estimates, loss, strict=True))
    brier = {k: float(v.mean()) for k, v in risk.items()}
    for k, r in (("none", "none"), ("full", "updated")):
        assert abs(brier[k] - ref["brier"][r]) < 1e-13
    rows = {
        k: {
            phase: trial.compare(v - risk["internal"], masks[phase], ctx[-1])
            for phase in prior.dev.PHASES
        }
        for k, v in risk.items()
        if k != "internal"
    }
    rows["relationOff"]["changed"] = audit["internal"]["changed"]
    protect = {
        k: trial.compare(risk["none"] - risk["internal"], masks[k], ctx[-1])
        for k in prior.dev.PROTECTED
    }
    checks = prior.prev.gates(rows, protect)
    return {
        "wrong": mean(error),
        "checks": checks,
        "pass": all(checks.values()),
        "brier": brier,
        "gains": rows,
        "protected": protect,
        "audit": audit,
    }


def report(replay, lock):
    path = fit.PATH.with_name("rtm-autoresearch-2408-rank.json")
    assert model.sha(path) == sweep.REF
    ref = json.loads(path.read_text())
    ctx = score.test.prepare(replay)
    inputs = verified(lock, ctx)
    early = ctx[4]["internal"]
    profiles = {
        k: evaluate(replay, ctx, stop, inputs, ref["profiles"][k])
        for k, stop in (("alarm", early), ("fourth", np.full_like(early, 3)))
    }
    return {
        "run": 2418,
        "train": SOURCE,
        "source": lock,
        "reference": sweep.REF,
        "draws": len(ctx[-1]),
        "profiles": profiles,
        "pass": all(p["pass"] for p in profiles.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    with redirect_stdout(sys.stderr):
        result = report(trial.prior.replay(), sys.argv[1])
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
