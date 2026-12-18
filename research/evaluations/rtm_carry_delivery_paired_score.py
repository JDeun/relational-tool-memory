"""R1961. Compare frozen paired-response timing against all R1958 controls."""

import json
from unittest.mock import patch

import numpy as np
import rtm_carry_delivery_attribution as reference
import rtm_carry_delivery_paired as model
import torch

old = reference.score
trial = old.trial
data = model.data
LOCK = "9ce425aff7ce67a4cd8b0896cff2e0dc02f589c2b62ba66224848910562adc0f"
NAMES = model.NAMES + old.NAMES


def load():
    assert data.sha(model.PATH) == LOCK and len(set(NAMES)) == 40
    saved = model.prepare()
    with np.load(model.PATH, allow_pickle=False) as f:
        assert set(saved) == set(f.files)
        for name, value in saved.items():
            np.testing.assert_array_equal(f[name], value)
    doc, base, p, previous, _ = old.load(reference.LOCK)
    ranks = np.concatenate([saved["choice"], previous])
    assert ranks.shape == (26, 384, 256)
    with np.load(model.center.model.PATH, allow_pickle=False) as f:
        delta = model.adjust(f["scores"])
    return doc, base, p, ranks, direction(delta[0], base)


def direction(delta, base):
    x = model.policy.batch()[-1]
    b = model.policy.logits(x, torch.zeros_like(x[..., 1, 5])).numpy()
    w = trial.scenarios()[-1][base["original"][:, None] ^ data.run.IDS][:, None, :] * (
        abs(b[:, data.INDEX]) < 2
    )

    def share(flag):
        return float((flag[:, data.INDEX] * w).sum() / w.sum())

    signs = {
        k: share(flag)
        for k, flag in (
            ("positive", delta > 0),
            ("negative", delta < 0),
            ("zero", delta == 0),
        )
    }
    assert abs(sum(signs.values()) - 1) < 1e-12
    return signs


def evaluate(doc, base, p, ranks, raw, names):
    _, _, matched, y, phase, novel = trial.prior.prev.source.direct.load()
    groups = trial.masks(base, matched, phase, novel)
    q = trial.scenarios()
    values = np.empty((len(q), len(names), 384, 64))
    changed = np.zeros((len(q), 2))
    for i, (rank, slot) in enumerate(doc["decisions"]):
        r = ranks[:, i]
        loc = slot[4 + r, data.run.IDS]
        for j in range(1, 9):
            code = np.where(r < j, 8 * r + loc, -1)
            assert not np.ptp(code.reshape(len(r), -1, 2**j), axis=1).any()
        pred = old.study.forecast(
            base, p, i, np.vstack([r, rank]), np.vstack([loc, slot])
        )
        loss = (pred - y.reshape(384, 64)[i]) ** 2
        values[:, :, i] = np.einsum("ci,ait->cat", q, loss, optimize=True)
        changed += (
            q[:, data.run.IDS ^ base["original"][i]]
            @ np.stack([r[0] < rank[0], r[0] > rank[0]], axis=1)
            / 384
        )
    np.testing.assert_allclose(
        values[-1], 0.5 * values[0] + 0.25 * (values[4] + values[5]), rtol=0, atol=1e-12
    )
    with patch.object(old.prior.old, "NAMES", names):
        rows = old.prior.old.compare(values, groups, raw["rows"])
    for case, (early, late) in zip(trial.CASES, changed, strict=True):
        rows[case]["timing"] = {"earlier": float(early), "later": float(late)}
    main = rows["mixture"]["effects"]
    gates = {
        "margin": min(min(v["panels"]) for v in main.values()) >= 0.0005,
        "paired": all(v["all"]["bounds"][0] > 0 for v in main.values()),
        "protected": all(main["mixture"][k]["mean"] >= 0 for k in trial.PROTECT),
        "original": rows["original"]["effects"]["mixture"]["all"]["mean"] >= -0.0005,
    }
    return rows, gates


def report():
    path = data.PATH.with_name("rtm-autoresearch-1958-centered.json")
    assert data.sha(path) == reference.REF
    raw = json.loads(path.read_text())
    assert raw["source"] == reference.LOCK
    doc, base, p, ranks, signs = load()
    rows, gates = evaluate(doc, base, p, ranks, raw, NAMES)
    main = rows["mixture"]["effects"]
    return {
        "run": 1961,
        "development": True,
        "source": LOCK,
        "reference": reference.REF,
        "newTargets": 0,
        "primary": NAMES[0],
        "rows": rows,
        "signals": signs,
        "gates": gates,
        "pass": all(gates.values()),
        "predictionMet": min(signs["positive"], signs["negative"]) >= 0.1
        and min(main["adaptive"]["panels"]) < 0.0005,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
