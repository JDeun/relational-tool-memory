"""R1913. Score a single internal choice against matched and fixed lookup controls."""

import json
import sys

import numpy as np
import rtm_carry_delivery_policy as run
import torch

review = run.data.review
REF = "3f12cf094ba2d4d2a3581f3843af03fb71c9b098f20b2feb96985afd08da8736"


def load(lock):
    assert run.study.sha(run.PATH) == lock
    doc, base = review.load(run.data.HELD)
    x = run.inputs()[-1]
    with np.load(run.PATH, allow_pickle=False) as f:
        assert str(f["source"]) == run.LOCK and tuple(f["names"]) == run.study.KINDS
        assert str(f["prompt"]) == run.PROMPT and tuple(f["ids"]) == tuple(run.IDS)
        np.testing.assert_array_equal(f["ordinary"], [6, 0])
        np.testing.assert_array_equal(f["off"], doc["choice"][0])
        assert f["checks"].shape == (6,) and np.max(abs(f["checks"])) < 1e-8
        for k, s in (
            ("weights", (5, 2, 8, 8)),
            ("loss", (5, 64)),
            ("scores", (5, 384, 16, 4)),
        ):
            assert f[k].shape == s and np.isfinite(f[k]).all()
        schedule = torch.randint(
            2048, (64, 32), generator=torch.Generator().manual_seed(191201)
        )
        np.testing.assert_array_equal(f["schedule"], schedule.numpy())
        choice = run.choose(x[None], torch.from_numpy(f["scores"])).numpy()
        np.testing.assert_array_equal(f["choice"], choice)
    doc["choice"] = np.concatenate((doc["choice"], choice), axis=0)
    return doc, base


def changes(choices, original):
    prefix = (original[:, None] ^ np.arange(16)) % 16
    prob = review.trial.scenarios()[-1].reshape(16, 16).sum(0)[prefix]
    return {
        k: float(((choices[i] != choices[0]) * prob).sum(1).mean())
        for i, k in enumerate(review.study.RULES + run.study.KINDS)
    }


def report(lock):
    doc, base = load(lock)
    ref = run.PATH.with_name("rtm-autoresearch-1908-review.json")
    assert run.study.sha(ref) == REF
    old = json.loads(ref.read_bytes())
    rows, gates = review.grade(doc, base, run.study.KINDS)
    for name, row in rows.items():
        for table in ("correctedFraction", "reviewedBrier"):
            for k, v in old["rows"][name][table].items():
                assert abs(v - row[table][k]) < 1e-12
    main = rows["mixture"]["effects"]
    predicted = (
        main["impact"]["future"]["mean"] > 0 and min(main["direct"]["panels"]) < 0.0005
    )
    return {
        "run": 1913,
        "source": lock,
        "previous": REF,
        "newTargets": 0,
        "development": True,
        "rows": rows,
        "gates": gates,
        "predictionMet": predicted,
        "pass": all(gates.values()),
        "changeFromImpact": changes(doc["choice"], base["original"]),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, allow_nan=False))
