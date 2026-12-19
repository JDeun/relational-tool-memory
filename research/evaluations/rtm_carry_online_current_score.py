"""R2128. Score frozen query-time forecasts against the original registered controls."""

import json
import sys

import numpy as np
import rtm_carry_online_broadcast_score as previous
import rtm_carry_online_current as trial
import torch

model = trial.model
score = previous.score
OLDER = "8bc1652d261938dbc06ee1720d375b15a9cfb0e694753db3ba844172b95831df"
TIME_LOCK = "ec7fce3328e17fe44eb7f823717deae2ec025d263367a63d1b1a8c9001ad6261"
NAMES = (*trial.NAMES, "wideMLP", "wideInternal", "exact", "base")
REQUIRED = ("mlp", "direct", "relationOff", "wideMLP", "wideInternal", "exact")


def validate(lock):
    assert model.sha(trial.PATH) == lock
    _, (x, m, h, p, on) = trial.load()
    with np.load(trial.PATH) as f, np.load(trial.WEIGHTS) as w:
        assert str(f["source"]) == str(w["source"]) == trial.LOCK
        assert str(f["weights"]) == model.sha(trial.WEIGHTS)
        assert tuple(f["names"]) == trial.NAMES and tuple(w["names"]) == trial.FIT
        assert str(w["prompt"]) == model.net.base.PROMPT and float(w["scale"]) > 0
        np.testing.assert_array_equal(w["ids"], model.net.base.IDS)
        np.testing.assert_array_equal(w["schedule"], model.order().numpy())
        for k in trial.FIT:
            assert w[k].size == (127 if k == "mlp" else 128)
            assert w[k + "_loss"].shape == (256,) and np.isfinite(w[k + "_loss"]).all()
        np.testing.assert_array_equal(f["ordinary"], [6, 0])
        assert f["checks"].shape == (6,) and abs(f["checks"]).max() < 1e-8
        s = torch.from_numpy(f["scores"])
        q = f["forecast"]
        assert q.shape == s.shape == (4, 384, 9, 64)
        assert s.isfinite().all() and s[-1].abs().max() < 1e-10
        # Reconstruct the two learned direct scores without the Qwen network.
        z = model.write(x.reshape(-1, 2, 8), torch.from_numpy(w["direct"]))
        a = z[..., 0] * z[..., 1]
        d = a[:, ::2] - a[:, 1::2]
        direct = d[:, 3] - d.mean(-1)
        mlp = model.read(None, x.reshape(-1, 2, 8), torch.from_numpy(w["mlp"]), "mlp")
        for raw, target in zip((direct, mlp), s[1:3], strict=True):
            torch.testing.assert_close(raw.reshape(p.shape), target, rtol=0, atol=1e-11)
        np.testing.assert_allclose(
            trial.project(s, m, h, p, on).numpy(), q, rtol=0, atol=1e-12
        )
        np.testing.assert_allclose(q[-1], p, atol=1e-12, rtol=0)
        assert q.min() >= -1e-12 and q.max() <= 1 + 1e-12
    assert model.sha(previous.trial.PATH) == OLDER
    with np.load(previous.trial.PATH) as f:
        keys = tuple(f["names"])
        assert keys == previous.trial.NAMES
        extra = f["forecast"][
            [keys.index(k) for k in ("mlp", "small", "exact", "base")]
        ]
    return np.concatenate((q, extra))


def risks(q):
    _, _, matched, y, phase, novel = score.prior.prev.source.direct.load()
    with np.load(model.inputs.old.PATH) as f:
        masks = score.masks(f, matched, phase, novel)
    masks["recovered"] = masks["returnedRule"] | masks["returnedFault"]
    assert model.sha(previous.timing.PATH) == TIME_LOCK
    with np.load(previous.timing.PATH) as f:
        masks["lag"] = masks["recovered"] & f["lag"].reshape(3, 128, 64)
    loss = (q - y.reshape(384, 1, 64)) ** 2
    risk = np.einsum("ahpt,p->aht", loss, model.inputs.old.data.WEIGHT).reshape(
        len(q), 3, 128, 64
    )
    return risk, masks


def contrast(d, draws, masks):
    return {
        k: score.prior.prev.paired.estimate(d, draws, masks[k])
        for k in ("all", "recovered", "lag", *score.PROTECT)
    }


def gates(results, required=REQUIRED):
    gain = [results[k]["recovered"] for k in required]
    return {
        "margin": min(r["mean"] for r in gain) >= 0.0005,
        "positive": min(r["bounds"][0] for r in gain) > 0,
        "protected": min(results["base"][k]["mean"] for k in ("change", "fault")) >= 0,
        "overall": min(results[k]["all"]["mean"] for k in ("base", "exact")) >= -0.0005,
    }


def report(lock):
    risk, masks = risks(validate(lock))
    draws = score.prior.prev.paired.draws()
    primary = {
        k: contrast(v - risk[0], draws, masks)
        for k, v in zip(NAMES[1:], risk[1:], strict=True)
    }
    checks = gates(primary)
    return {
        "run": 2128,
        "source": lock,
        "previous": OLDER,
        "draws": len(draws),
        "primary": primary,
        "gates": checks,
        "pass": all(checks.values()),
        "vsBase": {
            k: contrast(risk[-1] - v, draws, masks)
            for k, v in zip(NAMES[:-1], risk[:-1], strict=True)
        },
        "brier": dict(zip(NAMES, risk.mean((1, 2, 3)).tolist(), strict=True)),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))
