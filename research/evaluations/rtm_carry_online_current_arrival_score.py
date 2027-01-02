"""R2209. Audit both reads, then compare fixed differences against single reads."""

import json
import sys

import numpy as np
import rtm_carry_online_current_arrival as trial
import rtm_carry_online_current_recovery_gate_score as controls
import torch

prior = controls.prior
review = prior.review
model = trial.model
GATE = "e83c2620b2fa674376a40d8ef9adf40a9c91824a6d1694af98e1ac727e4322c4"
OLD = ("oldInternal", "oldDirect", "oldMLP", "oldConstant")
NAMES = (*prior.NAMES, *OLD, "scalar", "soft")


def validate(
    lock, *, pair_builder=trial.pairs, weights_path=trial.WEIGHTS, output=trial.PATH
):
    assert model.sha(output) == lock
    source, p, _, use = prior.validate(controls.previous.FORECAST)
    assert source == controls.gate.scalar.LOCK
    doc = trial.data.load(source)
    x = pair_builder(doc["test_x"], use)
    with np.load(output) as f, np.load(weights_path) as w:
        assert str(f["weights"]) == model.sha(weights_path)
        assert str(f["source"]) == str(w["source"]) == source
        assert tuple(f["names"]) == trial.NAMES and tuple(w["names"]) == trial.FIT
        np.testing.assert_array_equal(w["ids"], model.net.base.IDS)
        np.testing.assert_array_equal(w["schedule"], model.order().numpy())
        assert str(w["prompt"]) == model.net.base.PROMPT and float(w["scale"]) > 0
        np.testing.assert_array_equal(f["ordinary"], [6, 0])
        assert f["checks"].shape == (6,) and abs(f["checks"]).max() < 1e-8
        for k in trial.FIT:
            assert w[k].size == {"constant": 1, "mlp": 127}.get(k, 128)
            loss = w[k + "_loss"]
            assert loss.shape == (256,) and np.isfinite(loss).all()
        raw, q = f["raw"], f["forecast"]
        assert raw.shape == (6, int(use.sum()), 2) and np.isfinite(raw).all()
        assert q.shape == (6, *use.shape)
        z = model.write(x.flatten(0, 1), torch.from_numpy(w["direct"]))
        prod = z[..., 0] * z[..., 1]
        a = prod[:, ::2] - prod[:, 1::2]
        np.testing.assert_allclose(
            raw[1].ravel(), (a[:, 3] - a.mean(-1)).numpy(), rtol=0, atol=1e-10
        )
        for j, k in ((2, "mlp"), (3, "constant")):
            v = trial.data.fit.scores(None, x, k, torch.from_numpy(w[k]))
            np.testing.assert_allclose(raw[j], v.numpy(), rtol=0, atol=1e-10)
    assert abs(raw[4]).max() < 1e-10
    d = raw[..., 0] - raw[..., 1]
    same = x[:, 0, 1, 6].numpy() == 0
    assert abs(d[:, same]).max() < 1e-10 and not d[3].any()
    d[:, same] = 0
    d[4] = 0
    s = np.zeros_like(q)
    s[:, use] = d
    np.testing.assert_allclose(
        q, np.clip(p[4] + np.tanh(s) * (p[4] - p[-1]), 0, 1), rtol=0, atol=1e-12
    )
    for i in (3, 4):
        np.testing.assert_array_equal(q[i], p[4])
    with np.load(trial.data.trial.inputs.PATH) as f:
        for arr in (*s, *q):
            assert (
                trial.data.trial.inputs.twin.prior.prefix.audit(
                    arr, f["test_steps"], f["test_flips"]
                )[1]
                < 1e-10
            )
    assert model.sha(controls.gate.PATH) == GATE
    assert model.sha(controls.gate.scalar.PATH) == controls.SCALAR
    with np.load(controls.gate.PATH) as g, np.load(controls.gate.scalar.PATH) as u:
        assert (
            str(g["source"]) == str(u["source"]) == source and g["names"][0] == "soft"
        )
        combined = np.concatenate(
            [q, p[-2:], p[:4], u["forecast"][None], g["forecast"][:1]]
        )
    assert len(combined) == len(NAMES)
    return combined, s, use


def movement(s, possible):
    w = review.select.WEIGHT
    denom = possible.sum(-1) @ w

    def share(mask):
        return float(((mask & possible).sum(-1) @ w).sum() / denom.sum())

    return {"amplified": share(s > 1e-12), "attenuated": share(s < -1e-12)}


def gates(rows):
    result = prior.gates(rows)
    result["extra"] = all(
        rows[k]["all"]["bounds"][0] > 0 for k in (*OLD, "scalar", "soft")
    )
    return result


def report(lock):
    p, s, use = validate(lock)
    risk, masks = review.previous.risks(p)
    draws = review.paired.draws()
    rows = {
        k: {
            phase: review.paired.estimate(risk[i] - risk[0], draws, masks[phase])
            for phase in prior.previous.PHASES
        }
        for i, k in enumerate(NAMES)
        if i
    }
    checks = gates(rows)
    possible = use & (abs(p[4] - p[NAMES.index("none")]) > 1e-12)
    moves = {k: movement(v, possible) for k, v in zip(trial.NAMES, s, strict=True)}
    return {
        "run": 2209,
        "source": lock,
        "weights": model.sha(trial.WEIGHTS),
        "comparison": controls.previous.FORECAST,
        "gate": GATE,
        "scalar": controls.SCALAR,
        "names": list(NAMES),
        "draws": len(draws),
        "pairs": int(use.sum()),
        "movement": moves,
        "bidirectional": min(moves["internal"].values()) >= 0.01,
        "brier": risk.mean((1, 2, 3)).tolist(),
        "primary": rows,
        "gates": checks,
        "pass": all(checks.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))
