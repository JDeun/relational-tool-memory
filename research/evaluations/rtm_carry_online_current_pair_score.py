"""R2142. Check trust direction at delivery time and subsequent tool risk."""

import json
import sys

import numpy as np
import rtm_carry_online_current_pair as pair
import rtm_carry_online_current_sparse as sparse
import torch

previous = pair.twin.prior.prefix.previous
model = pair.model
SPARSE = "fb9a089e5a212cdef6fb2958ac16dab8de40d582f87089c60b7eff183085c613"
CONSTANT = model.PATH.with_name("rtm-autoresearch-2137-constant.npz")
CONST = "215106c54b68b5243b96090530441144a9da9f82f3fd64583f4a36a4e25d9d14"
REQUIRED = ("mlp", "direct", "relationOff", "immediate", "up", "exact")
NAMES = (*pair.base.NAMES, "immediate", "up", "exact", "base")


def validate(lock):
    assert model.sha(pair.PATH) == lock
    with np.load(pair.PATH) as f, np.load(pair.WEIGHTS) as w:
        assert str(f["weights"]) == model.sha(pair.WEIGHTS) and str(w["source"]) == str(
            f["source"]
        )
        assert (
            tuple(f["names"]) == pair.base.NAMES and tuple(w["names"]) == pair.base.FIT
        )
        assert str(w["prompt"]) == model.net.base.PROMPT and float(w["scale"]) > 0
        np.testing.assert_array_equal(w["ids"], model.net.base.IDS)
        np.testing.assert_array_equal(w["schedule"], model.order().numpy())
        for k in pair.base.FIT:
            assert w[k].size == (127 if k == "mlp" else 128)
            assert w[k + "_loss"].shape == (256,) and np.isfinite(w[k + "_loss"]).all()
        np.testing.assert_array_equal(f["ordinary"], [6, 0])
        assert f["checks"].shape == (6,) and abs(f["checks"]).max() < 1e-8
        _, (x, q, count, m, h, p) = pair.load(str(f["source"]))
        s = torch.from_numpy(f["scores"])
        pred = f["forecast"]
        assert s.shape == (4, 384, 9, 8, 2) and s.isfinite().all()
        assert (
            pred.shape == (4, 384, 9, 64) and 0 <= pred.min() <= pred.max() <= 1 + 1e-12
        )
        assert s[-1].abs().max() < 1e-10
        z = model.write(x.reshape(-1, 2, 8), torch.from_numpy(w["direct"]))
        a = z[..., 0] * z[..., 1]
        d = a[:, ::2] - a[:, 1::2]
        direct = d[:, 3] - d.mean(-1)
        mlp = model.read(None, x.reshape(-1, 2, 8), torch.from_numpy(w["mlp"]), "mlp")
        for raw, target in zip((direct, mlp), s[1:3], strict=True):
            torch.testing.assert_close(
                raw.reshape(target.shape), target, rtol=0, atol=1e-11
            )
        for i, v in enumerate(s):
            rebuilt = pair.project(v, q, count, m, h, p)
            np.testing.assert_allclose(rebuilt.numpy(), pred[i], rtol=0, atol=1e-12)
        np.testing.assert_allclose(pred[-1], p, rtol=0, atol=1e-12)
    with np.load(model.inputs.PATH) as f:
        audit = pair.twin.prior.prefix.audit(
            np.moveaxis(pred, 0, -1), f["test_steps"], f["test_flips"]
        )
        assert audit[1] < 1e-10
    log = pair.tilt(s, q)
    error = (log * (1 - q) + pair.tilt(s.flip(-1), 1 - q) * q).abs().max().item()
    assert error < 1e-14
    assert model.sha(sparse.PATH) == SPARSE and model.sha(CONSTANT) == CONST
    assert model.sha(previous.previous.trial.PATH) == previous.OLDER
    with np.load(sparse.PATH) as f:
        immediate = f["forecast"][sparse.NAMES.index("immediate_internal")]
    with np.load(CONSTANT) as f:
        up = f["forecast"][tuple(f["names"]).index("up")]
    with np.load(previous.previous.trial.PATH) as f:
        exact, base = f["forecast"][
            [tuple(f["names"]).index(k) for k in ("exact", "base")]
        ]
    return np.stack([*pred, immediate, up, exact, base]), log.numpy(), error, audit


def report(lock):
    preds, log, err, audit = validate(lock)
    risk, masks = previous.risks(preds)
    draws = previous.score.prior.prev.paired.draws()
    primary = {
        k: previous.contrast(risk[NAMES.index(k)] - risk[0], draws, masks)
        for k in NAMES[1:]
    }
    stats = {}
    for k, z in zip(pair.base.NAMES, log, strict=True):

        def average(v):
            return float(v.mean((0, 2)) @ model.inputs.old.data.WEIGHT)

        stats[k] = {
            "mean": average(z),
            "positive": average(z > 1e-10),
            "negative": average(z < -1e-10),
            "magnitude": average(abs(z)),
        }
    checks = previous.gates(primary, REQUIRED)
    checks["signs"] = (
        min(stats["internal"][k] for k in ("positive", "negative")) >= 0.05
    )
    checks["change"] = primary["immediate"]["change"]["bounds"][0] > 0
    return {
        "run": 2142,
        "source": lock,
        "primary": primary,
        "draws": len(draws),
        "stats": stats,
        "maxCenterError": err,
        "prefix": audit,
        "pass": all(checks.values()),
        "gates": checks,
        "brier": dict(zip(NAMES, risk.mean((1, 2, 3)).tolist(), strict=True)),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))
