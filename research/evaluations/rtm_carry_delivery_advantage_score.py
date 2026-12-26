"""R1941. Compare stopping losses with identical features, order, controls and history budget."""

import json
import sys
from unittest.mock import patch

import numpy as np
import rtm_carry_delivery_advantage_policy as model
import rtm_carry_delivery_threshold_score as old
import torch

data = old.data
study = old.study
trial = old.trial
run = study.run
NAMES = tuple("advantage_" + k for k in model.prior.KINDS) + old.NAMES
REF = "eee02b225d708913d252c4192bc58a5b63b12280ea54a752eeeb41ba67544506"
REF2 = "bc709cfbc64258596c05cd9d2abae4f700c496bcf2319aca1fb78f40ecfe21d0"


def load(lock):
    assert data.sha(model.PATH) == lock and data.sha(old.method.PATH) == old.LOCK
    assert len(set(NAMES)) == 27
    doc, base, p, earlier = old.prev.load(model.REFERENCE)
    with (
        np.load(model.PATH, allow_pickle=False) as f,
        np.load(model.prior.PATH, allow_pickle=False) as ref,
    ):
        for key in (
            "source",
            "names",
            "schedule",
            "off",
            "ids",
            "prompt",
            "ordinary",
            "checkNames",
        ):
            np.testing.assert_array_equal(f[key], ref[key])
        assert (
            str(f["reference"]) == model.REFERENCE and str(f["advantage"]) == model.LOCK
        )
        assert (
            abs(f["checks"]).max() < 1e-8
            and np.isfinite(f["scores"]).all()
            and np.isfinite(f["loss"]).all()
        )
        test = model.prior.batch()[-1]
        decisions = model.prior.choose(
            test[None], torch.from_numpy(f["scores"])
        ).numpy()
        np.testing.assert_array_equal(decisions, f["choice"])
    with np.load(old.method.PATH, allow_pickle=False) as f:
        common = f["choice"]
    return doc, base, p, np.concatenate([decisions, common[None], earlier], axis=0)


def risks(doc, base, p, all_ranks, y):
    q = trial.scenarios()
    values = np.empty((len(q), len(NAMES), 384, 64))
    changes = np.zeros((len(q), 6))
    assert all_ranks.shape == (13, 384, 256)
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
            q[:, run.IDS ^ base["original"][j]] @ (ranks[:6] != ranks[7:]).T / 384
        )
    np.testing.assert_allclose(
        values[-1], 0.5 * values[0] + 0.25 * (values[4] + values[5]), rtol=0, atol=1e-12
    )
    return values, changes


def report(lock):
    reference = old.method.PATH.with_name("rtm-autoresearch-1937-threshold.json")
    prev = old.method.PATH.with_name("rtm-autoresearch-1935-stopping-policy.json")
    assert data.sha(reference) == REF and data.sha(prev) == REF2
    published = json.loads(reference.read_text())
    original = json.loads(prev.read_text())
    assert published["reference"] == REF2 and original["source"] == model.REFERENCE
    docs = load(lock)
    _, _, matched, y, phase, novel = trial.prior.prev.source.direct.load()
    groups = trial.masks(docs[1], matched, phase, novel)
    values, changes = risks(*docs, y)
    with patch.object(old, "NAMES", NAMES):
        rows = old.compare(values, groups, published["rows"])
    for case, changed in zip(trial.CASES, changes, strict=True):
        rows[case]["timingChange"] = dict(zip(NAMES[:6], changed.tolist(), strict=True))
        for k, v in original["rows"][case]["brier"].items():
            assert abs(rows[case]["brier"][k] - v) < 1e-12
    main = rows["mixture"]["effects"]
    gates = {
        "margin": min(min(v["panels"]) for v in main.values()) >= 0.0005,
        "paired": all(v["all"]["bounds"][0] > 0 for v in main.values()),
        "protected": all(main["mixture"][k]["mean"] >= 0 for k in trial.PROTECT),
        "original": rows["original"]["effects"]["mixture"]["all"]["mean"] >= -0.0005,
    }
    return {
        "run": 1941,
        "development": True,
        "source": lock,
        "comparison": REF,
        "newTargets": 0,
        "primary": NAMES[0],
        "rows": rows,
        "gates": gates,
        "pass": all(gates.values()),
        "predictionMet": main["internal"]["all"]["mean"] > 0
        and min(main["adaptive"]["panels"]) < 0.0005,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))
