"""R1935. Compare learned stopping times on a full horizon using equal query budgets."""

import json
import sys

import numpy as np
import rtm_carry_delivery_stopping_policy as policy
import torch

data = policy.data
study = data.study
trial = study.trial
run = data.run
NAMES = policy.KINDS + study.NAMES


def load(lock):
    assert data.sha(policy.PATH) == lock
    test = policy.batch()[-1]
    with np.load(policy.PATH, allow_pickle=False) as f:
        assert str(f["source"]) == policy.LOCK and tuple(f["names"]) == policy.KINDS
        np.testing.assert_array_equal(f["ordinary"], [6, 0])
        assert np.max(abs(f["checks"])) < 1e-8 and np.isfinite(f["loss"]).all()
        assert np.isfinite(f["scores"]).all() and f["scores"].shape == (6, 384, 254)
        np.testing.assert_array_equal(
            f["schedule"],
            torch.randperm(
                128, generator=torch.Generator().manual_seed(193401)
            ).numpy(),
        )
        choice = policy.choose(test[None], torch.from_numpy(f["scores"])).numpy()
        np.testing.assert_array_equal(choice, f["choice"])
        np.testing.assert_array_equal(
            f["off"], policy.choose(test, torch.zeros_like(test[..., 1, 5])).numpy()
        )
        ref = f["off"]
    doc, base, p = study.verify()
    np.testing.assert_array_equal(doc["decisions"][:, 0, 0], ref)
    assert len(set(NAMES)) == 20
    return doc, base, p, choice


def combine(rank, slot, learned):
    assert learned.shape == (6, 256) and 0 <= learned.min() <= learned.max() < 8
    which = slot[4 + learned, run.IDS]
    assert (which <= learned).all()
    for j in range(1, 9):
        decided = np.where(learned < j, 8 * learned + which, -1)
        assert not np.ptp(decided.reshape(len(learned), -1, 2**j), axis=1).any()
    return np.vstack([learned, rank]), np.vstack([which, slot])


def grade(doc, base, p, choice, y, matched, phase, novel):
    q = trial.scenarios()
    values = np.empty((len(q), len(NAMES), 384, 64))
    changed = np.zeros((len(q), len(NAMES) - 2))
    timing = np.zeros((len(q), len(NAMES) - 2, 8))
    for j, (rank, slot) in enumerate(doc["decisions"]):
        r, s = combine(rank, slot, choice[:, j])
        pred = study.forecast(base, p, j, r, s)
        losses = (pred - y.reshape(-1, 64)[j]) ** 2
        values[:, :, j] = np.einsum("ci,ait->cat", q, losses, optimize=True)
        flips = run.IDS ^ base["original"][j]
        changed += q[:, flips] @ (r != rank[0]).T / 384
        timing += (
            np.einsum("ci,aik->cak", q[:, flips], np.eye(8)[r], optimize=True) / 384
        )
    np.testing.assert_allclose(
        values[-1], 0.5 * values[0] + 0.25 * (values[4] + values[5]), rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(timing.sum(-1), 1, atol=1e-12, rtol=0)
    ref = data.PATH.with_name("rtm-autoresearch-1931-stopping.json")
    assert data.sha(ref) == data.bound.SCORE
    old = json.loads(ref.read_text())["rows"]
    groups = trial.masks(base, matched, phase, novel)
    weights = trial.prior.prev.paired.draws()
    rows = {}
    for case, risk, c, h in zip(trial.CASES, values, changed, timing, strict=True):
        effects = {}
        for k, loss in zip(NAMES[1:], risk[1:], strict=True):
            d = (loss - risk[0]).reshape(3, 128, 64)
            effects[k] = {
                key: trial.prior.prev.paired.estimate(d, weights, groups[key])
                for key in ("all", *trial.PROTECT)
                if case == "mixture" or key == "all"
            }
            effects[k]["panels"] = d.mean((1, 2)).tolist()
        rows[case] = {
            "effects": effects,
            "brier": dict(zip(NAMES, risk.mean((1, 2)).tolist(), strict=True)),
            "timing": dict(zip(NAMES[:-2], h.tolist(), strict=True)),
            "changed": dict(zip(NAMES[:-2], c.tolist(), strict=True)),
        }
        for field in ("brier", "timing"):
            for k, v in old[case][field].items():
                np.testing.assert_allclose(rows[case][field][k], v, rtol=0, atol=1e-12)
    return rows


def report(lock):
    docs = load(lock)
    _, _, matched, y, phase, novel = trial.prior.prev.source.direct.load()
    rows = grade(*docs, y, matched, phase, novel)
    main = rows["mixture"]["effects"]
    gates = {
        "margin": min(min(v["panels"]) for v in main.values()) >= 0.0005,
        "paired": all(v["all"]["bounds"][0] > 0 for v in main.values()),
        "protected": all(main["mixture"][k]["mean"] >= 0 for k in trial.PROTECT),
        "original": rows["original"]["effects"]["mixture"]["all"]["mean"] >= -0.0005,
    }
    predicted = (
        rows["mixture"]["changed"]["internal"] >= 0.01
        and main["fixed4"]["all"]["mean"] > 0
        and min(main["adaptive"]["panels"]) < 0.0005
    )
    return {
        "run": 1935,
        "development": True,
        "source": lock,
        "newTargets": 0,
        "primary": "internal",
        "rows": rows,
        "gates": gates,
        "pass": all(gates.values()),
        "predictionMet": predicted,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))
