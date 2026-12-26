"""R2149–2150. Charge once at request time and isolate policy and reader effects."""

import json
import sys

import numpy as np
import rtm_carry_online_current_review_verify as verify
import rtm_carry_online_current_score as previous
import torch

trial = verify.trial
select = trial.select
model = verify.model
paired = previous.score.prior.prev.paired
PRICE = 0.0001


def load(lock):
    assert model.sha(verify.PATH) == lock
    with np.load(verify.PATH) as f:
        assert model.sha(trial.PATH) == str(f["source"])
        with np.load(trial.PATH) as g:
            data = trial.prepare(str(g["source"]))
            assert set(data) == set(g.files)
            for k, v in data.items():
                np.testing.assert_array_equal(v, g[k])
        check = verify.validate(data, {k: f[k] for k in f.files})
        n = len(f["history"])
    with np.load(select.PATH) as f:
        cuts = f["cuts"].tolist()
    return data, check, n, cuts


def paid(raw, start):
    charges = np.einsum("ahpt,p->aht", start[..., None] == np.arange(64), select.WEIGHT)
    assert np.allclose(
        charges.sum(-1), (start < 64) @ select.WEIGHT, atol=1e-15, rtol=0
    )
    return raw + PRICE * charges.reshape(-1, 3, 128, 64)[None]


def frequencies(doc, names=select.POLICIES):
    def rate(mask):
        return float((mask @ select.WEIGHT).mean())

    rows = {}
    for i, k in enumerate(names):
        selected = doc["choices"][i]
        call = selected >= 0
        wrong = (((doc["flips"] >> np.maximum(selected, 0)) & 1) > 0) & call
        arrived = doc["arrived"][i] < 64
        late = call & (doc["start"][i] + 2 >= 64)
        assert np.array_equal(wrong & ~late, arrived)
        count = rate(call)
        repaired = rate(arrived)
        remaining = arrived & (doc["repaired"][i] != 0)
        rows[k] = {
            "call": count,
            "late": rate(late),
            "wrong": rate(wrong),
            "effective": repaired,
            "precision": rate(wrong) / count if count else None,
            "remainingGivenRepair": rate(remaining) / repaired if repaired else None,
            "agreement": rate(selected == doc["choices"][0]),
            "sameRequest": rate(call & (selected == doc["choices"][0])),
            "pathsDifferent": int((selected != doc["choices"][0]).sum()),
        }
    return rows


def crossed(risk, draws, mask):
    def diff(a, b):
        return paired.estimate(b - a, draws, mask)

    names = trial.read.NAMES
    policies = {}
    for i, k in enumerate(names):
        policies[k] = {
            name: diff(risk[i, 0], risk[i, j]) for j, name in enumerate(names) if j
        }
    readers = {name: diff(risk[0, 0], risk[j, 0]) for j, name in enumerate(names) if j}
    return {
        "policy": policies,
        "reader": readers,
        "pass": all(r["bounds"][0] > 0 for d in policies.values() for r in d.values()),
    }


def report(lock):
    data, check, n, cuts = load(lock)
    forecasts = data["forecast"]
    assert forecasts.shape == (4, 7, 384, 9, 64)
    raw, masks = previous.risks(forecasts.reshape(-1, 384, 9, 64))
    raw = raw.reshape(4, 7, 3, 128, 64)
    net = paid(raw, data["start"])
    draws = paired.draws()
    stats = frequencies(data)
    primary = {}
    for j, name in enumerate(select.POLICIES[1:], 1):
        i = j if j < 4 else 0
        row = previous.contrast(raw[i, j] - raw[0, 0], draws, masks)
        row["net"] = paired.estimate(net[i, j] - net[0, 0], draws, masks["all"])
        primary[name] = row
    gates = {
        "positive": min(row["net"]["bounds"][0] for row in primary.values()) > 0,
        "protected": min(primary["none"][k]["mean"] for k in ("change", "fault")) >= 0,
    }
    other = crossed(net, draws, masks["all"])
    return {
        "run": 2149,
        "source": lock,
        "delayed": str(data["source"]),
        "price": PRICE,
        "readers": list(trial.read.NAMES),
        "policies": list(select.POLICIES),
        "draws": len(draws),
        "gates": gates,
        "pass": all(gates.values()),
        "cuts": cuts,
        "validation": check,
        "uniqueReplays": n,
        "brier": raw.mean((2, 3, 4)).tolist(),
        "costAdjusted": net.mean((2, 3, 4)).tolist(),
        "primary": primary,
        "frequencies": stats,
        "crossed": {
            "run": 2150,
            **other,
            "highAgreement": stats["relationOff"]["agreement"] >= 0.95,
        },
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))
