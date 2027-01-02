"""R4963. Check sensitivity to archived panels and all two-signal gates."""

import hashlib
import json
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_guard_directions as guard

REG = "40380fd0f7ab765f5670b35da7386b3bf5db7e0f"
GATE = "27c24fc247b0fc8d7f9961d22bc91916ab63baeedfcb5fe602d9aa8b2931d035"
DIRECTIONS = "e9b19a6d5407e794df000e76deaadf1896297f5a162a391a9d597cab1a8c13b4"
BASE = Path("research/results")


def locked(name, h):
    p = BASE / f"rtm-autoresearch-{name}"
    assert hashlib.sha256(p.read_bytes()).hexdigest() == h
    return p


def actions(gain):
    # Bits in the action index select disjoint events. No additive approximation.
    _, always, avoid, fault, correct, both, other = np.moveaxis(gain, -1, 0)
    parts = np.stack([avoid - both, fault - other, both, other], axis=-1)
    select = (np.arange(16)[:, None] >> np.arange(4)) & 1
    result = parts @ select.T
    for idx, source in [
        (15, always),
        (5, avoid),
        (10, fault),
        (12, correct),
        (4, both),
        (8, other),
    ]:
        np.testing.assert_allclose(result[..., idx], source, atol=1e-14, rtol=0)
    assert not result[..., 0].any()
    assert not np.any((np.abs(result) > 0) & (np.abs(result) < 1e-15))
    return result


def run():
    blend = json.loads(locked("4960-mixture-score.json", guard.LOCK).read_text())
    prev = json.loads(locked("4961-guard-directions.json", DIRECTIONS).read_text())
    data = json.loads(locked("4962-fault-gate.json", GATE).read_text())
    keys = blend["keys"]
    assert data["rules"] == [
        "ignore",
        "always",
        "avoidFault",
        "onlyFault",
        "correct",
        "correctAvoidFault",
        "correctOnlyFault",
    ]
    assert data["arms"] == ["Qwen4388", "Gemma4388", "Qwen4476"]
    mats = []
    for j, h in enumerate(blend["inputs"]):
        with np.load(locked(f"{4956 + j}-mixture.npz", h)) as z:
            assert z["arms"].tolist() == data["arms"] and z["panels"].tolist() == keys
            mats.append(z["gains"])
    mats = np.stack(mats)
    source = np.array([[s["rows"][k]["gain"] for k in keys] for s in data["panels"]])
    observed = np.array([data["means"][k]["gain"] for k in keys])
    assert np.array_equal(source.mean(0), observed)
    assert source.shape == (4, 24, 3, 5, 7)
    allg = actions(source)
    np.testing.assert_allclose(allg.mean(0), actions(observed), rtol=0, atol=1e-14)
    overall = np.array([k.endswith("/all") for k in keys])
    protected = np.flatnonzero(~overall)
    pair = np.array([i for i, k in enumerate(keys) if k.endswith("/fourth/fault")])
    assert len(protected) == 20 and len(pair) == 2
    splits = {"full": [0, 1, 2, 3]}
    for j in range(4):
        splits[f"omit{j + 1}"] = [i for i in range(4) if i != j]
        splits[f"only{j + 1}"] = [j]
    results = {}
    winners = None
    for split, idx in splits.items():
        g = mats[idx].mean(0)
        policies = allg[idx].mean(0)
        counts = (policies[protected] < 0).sum(0)
        pos = (policies[overall] > 0).sum(0)
        accepted = (counts == 0) & (pos == 4)
        if not split.startswith("only"):
            winners = accepted.copy() if winners is None else winners & accepted
        certificates = {}
        for a, name in enumerate(data["arms"]):
            witnesses = {}
            for label, ids in [("faultPair", pair), ("all", protected)]:
                row = guard.witness(g[ids, a], [keys[j] for j in ids], blend["methods"])
                if label == "all" and split == "full":
                    assert row == prev["results"][name]["*/*"]
                witnesses[label] = row
            certificates[name] = witnesses
        results[split] = {
            "panels": idx,
            "certificates": certificates,
            "gains": policies.tolist(),
            "losses": counts.tolist(),
            "positive": pos.tolist(),
            "pass": accepted.tolist(),
        }
    for j in range(4):
        omit = np.asarray(results[f"omit{j + 1}"]["gains"])
        np.testing.assert_allclose(
            (3 * omit + allg[j]) / 4, allg.mean(0), rtol=0, atol=1e-14
        )
    return {
        "run": 4963,
        "registration": REG,
        "inputs": [guard.LOCK, DIRECTIONS, GATE],
        "keys": keys,
        "arms": data["arms"],
        "methods": data["methods"],
        "bits": [
            "unchangedAvoid",
            "unchangedFault",
            "correctedAvoid",
            "correctedFault",
        ],
        "results": results,
        "robust": winners.tolist(),
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    print(json.dumps(run(), sort_keys=True, indent=2, allow_nan=False))
