"""R5134. Compare archived, erased, replaced and restored writes under frozen gates."""

import json
import sys

import numpy as np
import rtm_carry_online_budget_gate_conditional as conditional
import rtm_carry_online_budget_gate_replace as swap
import rtm_carry_online_budget_wait_forecasts as frozen
import torch

fit = conditional.fit
TOL = fit.TOL


def panel(i, ref, main):
    src = swap.path(i)
    sources, x, _, replaced, idx = swap.read_inputs(i)
    with np.load(src) as z:
        assert str(z["registration"]) == swap.REG and int(z["run"]) == 5130 + i
        assert tuple(z["arms"]) == swap.ARMS and tuple(z["names"]) == swap.NAMES
        assert z["source"].tolist() == sources and z["ordinary"].tolist() == [6, 0]
        np.testing.assert_array_equal(idx, z["indices"])
        np.testing.assert_array_equal(z["weights"], swap.pred.locks()[:2])
        scores = z["scores"]
        assert scores.shape == (2, 5, 6, len(x), 2) and np.isfinite(scores).all()
        assert abs(scores[:, :, 0] - scores[:, :, 3]).max() < 1e-12
        assert abs(scores[:, :, 1]).max() < 1e-8
        times = z["seconds"]
        assert (
            times.shape == (2, 5, 6) and np.isfinite(times).all() and (times > 0).all()
        )
    raw = fit.data.path(4 + i)
    assert swap.pred.sha(raw) == ref["checks"]["items"][4 + i]["hash"]
    with np.load(raw) as z:
        p = conditional.prepare(z, main)
    result = {}
    peak = 0.0
    for a, arm in enumerate(swap.ARMS):
        data = {}
        slot = 2 * a
        for j, name in enumerate(swap.NAMES):
            method = "direct" if name.startswith("direct") else "internal"
            m = fit.data.METHODS.index(method)
            w = ref["weights"][arm][method][i]
            assert w["held"] == [i, i + 4] and i + 4 not in w["trained"]
            weight = torch.tensor(w["weights"], dtype=torch.float64)
            readings = torch.from_numpy(np.tanh(scores[a, :, j]))
            if name in ("internal", "direct"):
                assert (p["read"][slot, :, m] - readings).abs().max() < 1e-8
            p["read"][slot, :, m] = readings
            features = fit.features(p, slot, method)
            values, _ = fit.evaluate(p, features, weight)
            data[name] = values.tolist()
            if name not in ("swapped", "directSwap"):
                expected = "off" if name == "relationOff" else method
                peak = max(
                    peak,
                    float(
                        abs(
                            values - ref["scores"][arm][expected]["panels"][4 + i]
                        ).max()
                    ),
                )
        result[arm] = data
    assert peak < 1e-12
    return {
        "run": 5130 + i,
        "hash": swap.pred.sha(src),
        "scores": result,
        "rows": len(idx),
        "changed": int((x[:, 1] != replaced[:, 1]).any(1).sum()),
        "error": peak,
        "medianSeconds": np.median(times, axis=(0, 1)).tolist(),
    }


def report():
    assert frozen.pred.sha(frozen.WEIGHTS) == frozen.LOCK
    ref = json.loads(frozen.WEIGHTS.read_text())
    keys = ref["keys"][24:]
    main = np.array([k.endswith("/all") for k in keys])
    assert len(keys) == 24 and main.sum() == 4
    records = []
    for i in range(4):
        record = panel(i, ref, main)
        print(i, record["error"], file=sys.stderr, flush=True)
        records.append(record)
    results = {}
    for arm in swap.ARMS:
        avg = {
            k: np.mean([r["scores"][arm][k] for r in records], axis=0)
            for k in swap.NAMES
        }
        original = avg["internal"]
        damage = original - avg["swapped"]
        direct = avg["direct"] - avg["directSwap"]
        shared = (damage > TOL) & (original > avg["relationOff"] + TOL)
        results[arm] = {
            "means": {k: v.tolist() for k, v in avg.items()},
            "damage": damage.tolist(),
            "directDamage": direct.tolist(),
            "jointWins": int(shared[main].sum()),
            "largerDamage": int((damage[main] > direct[main] + TOL).sum()),
            "guardJointWins": int(shared[~main].sum()),
            "guardLargerDamage": int((damage[~main] > direct[~main] + TOL).sum()),
        }
    return {
        "run": 5134,
        "registration": swap.REG,
        "source": frozen.LOCK,
        "keys": keys,
        "names": swap.NAMES,
        "panels": records,
        "results": results,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
