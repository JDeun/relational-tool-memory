"""R2234–2235. Separate transfer of direction from transfer of predictive gain."""

import json
import sys

import numpy as np
import rtm_carry_online_current_age_transfer as trial
import rtm_carry_online_current_matched_age_score as previous
import torch

model = trial.model
prior = previous.prior
review = prior.review
PATH = previous.trial.PATH.with_name("rtm-autoresearch-2233-age-transfer.npz")
SMALL = "abc1e3508c43b14e5f042fe49a2a9a7d415f92097e7b0bdc75f72c170cd7fbe1"


def agreement(a, b, possible, threshold):
    def mass(m):
        return float((m.sum(-1) @ review.select.WEIGHT).sum())

    eligible = possible & (np.abs(a) > threshold) & (np.abs(b) > threshold)
    total = mass(eligible)
    return {
        "coverage": total / mass(possible),
        "agreement": mass(eligible & ((a > 0) == (b > 0))) / total
        if total > 0
        else None,
    }


def validate(lock):
    assert model.sha(PATH) == lock and model.sha(previous.trial.WEIGHTS) == trial.LOCK
    p, small, use = previous.validate(SMALL)
    doc = previous.trial.base.data.load(trial.prior.INPUT)
    rows, u, idx = trial.inputs(doc["test_x"], use)
    np.testing.assert_array_equal(
        rows, previous.trial.pairs(doc["test_x"], use).numpy().reshape(-1, 2, 8)
    )
    with np.load(PATH) as f:
        assert str(f["revision"]) == trial.size.REVISION and float(f["scale"]) > 0
        assert str(f["source"]) == trial.prior.INPUT and str(f["weights"]) == trial.LOCK
        assert tuple(f["names"]) == trial.NAMES and f["seconds"].shape == (3,)
        np.testing.assert_array_equal(f["ordinary"], [6, 0])
        np.testing.assert_array_equal(f["idx"], idx)
        assert f["checks"].shape == (6,) and abs(f["checks"]).max() < 1e-8
        assert f["repeat"].shape == (3,) and abs(f["repeat"]).max() < 1e-10
        raw = f["raw"]
        assert (
            raw.shape == (3, len(u))
            and np.isfinite(raw).all()
            and abs(raw[1]).max() < 1e-10
        )
    values = raw[:, idx].reshape(3, -1, 2)
    d = values[..., 0] - values[..., 1]
    d[1] = 0
    same = rows[::2, 1, 6] == 0
    assert abs(d[:, same]).max() < 1e-10
    d[:, same] = 0
    s = np.zeros((3, *use.shape))
    s[:, use] = d
    with np.load(previous.trial.base.data.trial.inputs.PATH) as f:
        for v in s:
            assert (
                previous.trial.base.data.trial.inputs.twin.prior.prefix.audit(
                    v, f["test_steps"], f["test_flips"]
                )[1]
                < 1e-10
            )
    return p, small[0], s, use


def behavior(v, possible):
    c = np.tanh(v)
    return {
        **prior.movement(c, possible),
        "switch": previous.elapsed.switching(c, possible, 1e-12),
        "switch01": previous.elapsed.switching(c, possible, 0.01),
    }


def report(lock):
    p, small, s, use = validate(lock)
    keep = p[previous.NAMES.index("relationOff")]
    none = p[previous.NAMES.index("none")]
    possible = use & (abs(keep - none) > 1e-12)
    large = np.clip(keep + np.tanh(s) * (keep - none), 0, 1)
    np.testing.assert_array_equal(large[1], keep)
    risk, masks = review.previous.risks(np.concatenate((p, large)))
    draws = review.paired.draws()

    def contrast(diff, phases):
        return {k: review.paired.estimate(diff, draws, masks[k]) for k in phases}

    def evaluate(ref):
        rows = {
            k: contrast(
                ref[i] - ref[0],
                prior.prior.previous.PHASES if k == "none" else ("all", "returnedRule"),
            )
            for i, k in enumerate(previous.NAMES)
            if i
        }
        return rows, previous.gates(rows)

    ref = risk[:-3].copy()
    _, small_gates = evaluate(ref)
    for name, v in zip(trial.NAMES, risk[-3:], strict=True):
        ref[previous.NAMES.index(name)] = v
    rows, checks = evaluate(ref)
    return {
        "run": 2235,
        "source": lock,
        "small": SMALL,
        "revision": trial.size.REVISION,
        "draws": len(draws),
        "primary": rows,
        "gates": checks,
        "smallGates": small_gates,
        "pass": all(checks.values()) and all(small_gates.values()),
        "brier": dict(zip(previous.NAMES, ref.mean((1, 2, 3)).tolist(), strict=True)),
        "largeOverSmall": contrast(risk[0] - ref[0], ("all", "returnedRule")),
        "largeMovement": behavior(s[0], possible),
        "smallMovement": behavior(small, possible),
        "alignment": {
            name: agreement(np.tanh(s[0]), np.tanh(small), possible, t)
            for name, t in (("nonzero", 1e-12), ("visible", 0.01))
        },
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))
