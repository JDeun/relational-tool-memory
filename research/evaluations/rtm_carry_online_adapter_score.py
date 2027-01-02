"""R2091. Compare the accumulated two-write adapter against all registered controls."""

import json
import sys

import numpy as np
import rtm_carry_online_adapter as model
import rtm_carry_online_recovery_score as base
import torch

LOCK = "c64886fd320d1a567aa39e1063958a42f500dd70d5402f29f3a98d460298e35f"
PREVIOUS = "1fecc032937b12922f5e9156beb488f5beb617ad88a88e1fc4c6888f6d196871"
SOURCE = model.PATH.with_name("rtm-autoresearch-2086-recovery.json")
score = base.score


def validate(lock):
    assert model.sha(model.PATH) == lock and model.sha(SOURCE) == PREVIOUS
    with np.load(model.PATH) as f, np.load(model.WEIGHTS) as w:
        assert str(f["source"]) == str(w["source"]) == LOCK
        assert str(f["weights"]) == model.sha(model.WEIGHTS)
        assert tuple(f["names"]) == model.NAMES and tuple(w["names"]) == model.FIT
        np.testing.assert_array_equal(f["ordinary"], [6, 0])
        assert f["checks"].shape == (6,) and np.max(abs(f["checks"])) < 1e-8
        np.testing.assert_array_equal(w["schedule"], model.order().numpy())
        assert str(w["prompt"]) == model.net.base.PROMPT
        np.testing.assert_array_equal(w["ids"], model.net.base.IDS)
        for k in model.FIT:
            assert w[k].size == (127 if k == "mlp" else 128)
            assert w[k + "_loss"].shape == (256,) and np.isfinite(w[k + "_loss"]).all()
        pred = f["forecast"]
        scores = torch.from_numpy(f["scores"])
    assert pred.shape == (len(model.NAMES), 384, 9, 64)
    assert scores.shape == (6, 384, 9, 8)
    assert np.isfinite(pred).all() and -1e-12 <= pred.min() <= pred.max() <= 1 + 1e-12
    assert scores.isfinite().all() and scores[-1].abs().max() < 1e-10
    _, (_, mass, hit, keep, steps) = model.load(LOCK)
    for j, s in enumerate(scores):
        np.testing.assert_allclose(
            pred[j], model.project(s, mass, hit, keep, steps), rtol=0, atol=1e-12
        )
    np.testing.assert_allclose(
        pred[6],
        model.project(scores[0], mass, hit, keep, steps, latest=True),
        rtol=0,
        atol=1e-12,
    )
    np.testing.assert_allclose(pred[5], keep, rtol=0, atol=1e-12)
    with np.load(model.inputs.old.PATH) as f:
        old = {k: f[k] for k in f.files}
    model.inputs.old.verify(old)
    np.testing.assert_array_equal(pred[7:], old["forecast"][[0, 3]])
    for i, t in enumerate(old["steps"]):
        for j, end in enumerate([*t, 64]):
            start = t[j - 1] if j else 0
            _, idx, inv = np.unique(
                old["flips"][i] % (1 << j), return_index=True, return_inverse=True
            )
            q = pred[:, i, :, start:end]
            np.testing.assert_allclose(q, q[:, idx][:, inv], rtol=0, atol=1e-10)
    return pred, old


def gates(gain):
    return {
        "margin": all(r["recovered"]["mean"] >= 0.0005 for r in gain.values()),
        "positive": all(r["recovered"]["bounds"][0] > 0 for r in gain.values()),
        "panels": min(min(gain[k]["panels"]) for k in ("exact", "restore")) >= -0.0005,
        "protected": all(
            gain["restore"][k]["n"] and gain["restore"][k]["mean"] >= 0
            for k in score.PROTECT
        ),
    }


def report(lock):
    p, old = validate(lock)
    _, _, matched, y, phase, novel = score.prior.prev.source.direct.load()
    masks = score.masks(old, matched, phase, novel)
    masks["recovered"] = masks["returnedRule"] | masks["returnedFault"]
    draws = score.prior.prev.paired.draws()
    loss = (p - y.reshape(1, 384, 1, 64)) ** 2
    risk = np.einsum("ahpt,p->aht", loss, model.inputs.old.data.WEIGHT).reshape(
        len(p), 3, 128, 64
    )
    brier = dict(zip(model.NAMES, risk.mean((1, 2, 3)).tolist(), strict=True))
    reference = json.loads(SOURCE.read_text())
    for k in ("restore", "exact"):
        assert abs(reference["brier"][k] - brier[k]) < 1e-13
    gains = {}
    for j, k in enumerate(model.NAMES[1:], 1):
        d = risk[j] - risk[0]
        effects = {
            key: score.prior.prev.paired.estimate(d, draws, masks[key])
            for key in ("all", "recovered", *score.PROTECT)
        }
        effects["panels"] = d.mean((1, 2)).tolist()
        gains[k] = effects
    tests = gates(gains)
    return {
        "run": 2091,
        "source": lock,
        "brier": brier,
        "gain": gains,
        "gates": tests,
        "pass": all(tests.values()),
        "predictionMet": gains["latest"]["recovered"]["mean"] > 0
        and not all(tests.values()),
        "draws": len(draws),
        "requests": 24576,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))
