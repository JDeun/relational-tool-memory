"""R1958. Compare raw and centered inputs under the same stopping policy loss."""

import json
import sys
from unittest.mock import patch

import numpy as np
import rtm_carry_delivery_advantage_direction as direction
import rtm_carry_delivery_center_policy as model
import torch

prior = direction.prev
policy = model.policy
data = policy.data
study = data.study
trial = study.trial
run = data.run
REF = "02c3d0c46270497981cdb1075b8c25aef26705ceead4709c4e921ff25d695878"
NAMES = tuple("centered_" + k for k in policy.KINDS) + prior.NAMES


def load(lock):
    assert data.sha(model.PATH) == lock and len(set(NAMES)) == 33
    doc, base, p, old = prior.load(model.REF)
    test = policy.batch()[-1]
    with (
        np.load(model.PATH, allow_pickle=False) as f,
        np.load(model.model.PATH, allow_pickle=False) as ref,
    ):
        for k in (
            "source",
            "advantage",
            "reference",
            "schedule",
            "off",
            "names",
            "prompt",
            "ids",
            "checkNames",
            "ordinary",
        ):
            np.testing.assert_array_equal(f[k], ref[k])
        assert (
            data.sha(model.training.PATH) == str(f["center"]) == model.LOCK
            and str(f["prior"]) == model.REF
        )
        assert (
            np.max(abs(f["checks"])) < 1e-8
            and np.isfinite(f["scores"]).all()
            and np.isfinite(f["loss"]).all()
        )
        scores = f["scores"]
        new = policy.choose(test[None], torch.from_numpy(scores)).numpy()
        np.testing.assert_array_equal(new, f["choice"])
    b = policy.logits(test, torch.zeros_like(test[..., 1, 5])).numpy()
    with patch.object(direction, "NAMES", NAMES[:6]):
        signs, _ = direction.signs(b, scores, base["original"], trial.scenarios()[-1])
    return doc, base, p, np.concatenate([new, old]), signs


def report(lock):
    ref = data.PATH.with_name("rtm-autoresearch-1941-advantage.json")
    assert data.sha(ref) == REF
    raw = json.loads(ref.read_text())
    assert raw["source"] == model.REF
    doc, base, p, all_ranks, signs = load(lock)
    _, _, matched, y, phase, novel = trial.prior.prev.source.direct.load()
    groups = trial.masks(base, matched, phase, novel)
    q = trial.scenarios()
    values = np.empty((len(q), len(NAMES), 384, 64))
    changes = np.zeros((len(q), 6))
    assert all_ranks.shape == (19, 384, 256)
    for j, (rank, slot) in enumerate(doc["decisions"]):
        ranks = all_ranks[:, j]
        locations = slot[4 + ranks, run.IDS]
        for t in range(1, 9):
            code = np.where(ranks < t, 8 * ranks + locations, -1)
            assert not np.ptp(code.reshape(len(ranks), -1, 2**t), axis=1).any()
        out = study.forecast(
            base, p, j, np.vstack((ranks, rank)), np.vstack((locations, slot))
        )
        loss = (out - y.reshape(-1, 64)[j]) ** 2
        values[:, :, j] = np.einsum("ci,ait->cat", q, loss, optimize=True)
        changes += (
            q[:, run.IDS ^ base["original"][j]] @ (ranks[:6] != ranks[6:12]).T / 384
        )
    np.testing.assert_allclose(
        values[-1], 0.5 * values[0] + 0.25 * (values[4] + values[5]), rtol=0, atol=1e-12
    )
    with patch.object(prior.old, "NAMES", NAMES):
        rows = prior.old.compare(values, groups, raw["rows"])
    for case, changed in zip(trial.CASES, changes, strict=True):
        rows[case]["timingChange"] = dict(zip(NAMES[:6], changed.tolist(), strict=True))
    main = rows["mixture"]["effects"]
    gates = {
        "margin": min(min(v["panels"]) for v in main.values()) >= 0.0005,
        "paired": all(v["all"]["bounds"][0] > 0 for v in main.values()),
        "protected": all(main["mixture"][k]["mean"] >= 0 for k in trial.PROTECT),
        "original": rows["original"]["effects"]["mixture"]["all"]["mean"] >= -0.0005,
    }
    prediction = (
        min(signs[NAMES[0]][k]["all"] for k in ("positive", "negative")) >= 0.1
        and min(main["adaptive"]["panels"]) < 0.0005
    )
    return {
        "run": 1958,
        "development": True,
        "source": lock,
        "reference": REF,
        "newTargets": 0,
        "primary": NAMES[0],
        "rows": rows,
        "gates": gates,
        "pass": all(gates.values()),
        "predictionMet": prediction,
        "signals": signs,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))
