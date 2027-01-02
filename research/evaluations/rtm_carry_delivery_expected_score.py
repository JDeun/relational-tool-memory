"""R1916. Compare changed supervision while keeping evaluation costs observed."""

import json
import sys

import numpy as np
import rtm_carry_delivery_expected as run
import rtm_carry_delivery_policy_score as prev
import torch

review = prev.review
REF = "83ec0ae200833208553ba56773c693f3f2b050d0cebc5a1090c1302a9b580bc4"
EXTRA = tuple("expected_" + k for k in run.prior.study.KINDS) + run.prior.study.KINDS


def load(lock):
    doc, base = prev.load(run.LOCK)
    assert run.prior.study.sha(run.PATH) == lock
    with (
        np.load(run.PATH, allow_pickle=False) as f,
        np.load(run.prior.PATH, allow_pickle=False) as ref,
    ):
        assert str(f["prior"]) == run.LOCK
        for k in (
            "names",
            "prompt",
            "ids",
            "off",
            "source",
            "schedule",
            "ordinary",
            "checkNames",
        ):
            np.testing.assert_array_equal(f[k], ref[k])
        for k in ("weights", "checks", "loss", "scores", "choice"):
            assert f[k].shape == ref[k].shape and np.isfinite(f[k]).all()
        assert np.max(abs(f["checks"])) < 1e-8
        batch, terms = run.batch()
        np.testing.assert_array_equal(f["immediate"], terms)
        choice = run.prior.choose(
            batch[-1][None], torch.from_numpy(f["scores"])
        ).numpy()
        np.testing.assert_array_equal(choice, f["choice"])
    cut = len(review.study.RULES)
    doc["choice"] = np.concatenate(
        [doc["choice"][:cut], choice, doc["choice"][cut:]], axis=0
    )
    return doc, base


def report(lock):
    doc, base = load(lock)
    ref = run.PATH.with_name("rtm-autoresearch-1913-policy.json")
    assert run.prior.study.sha(ref) == REF
    old = json.loads(ref.read_bytes())
    rows, gates = review.grade(doc, base, EXTRA)
    for name, row in rows.items():
        for table in ("correctedFraction", "reviewedBrier"):
            for k, v in old["rows"][name][table].items():
                assert abs(v - row[table][k]) < 1e-12
    main = rows["mixture"]["effects"]
    predicted = (
        main["internal"]["current"]["mean"] > 0
        and min(main["impact"]["panels"]) < 0.0005
    )
    top = doc["choice"][len(review.study.RULES)]
    weights = (
        review.trial.scenarios()[-1]
        .reshape(16, 16)
        .sum(0)[(base["original"][:, None] ^ np.arange(16)) % 16]
    )
    different = {
        k: float(((top != c) * weights).sum(1).mean())
        for k, c in zip(review.study.RULES + EXTRA, doc["choice"], strict=True)
    }
    return {
        "run": 1916,
        "source": lock,
        "previous": REF,
        "development": True,
        "newTargets": 0,
        "rows": rows,
        "pass": all(gates.values()),
        "gates": gates,
        "predictionMet": predicted,
        "differenceFromCandidate": different,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, allow_nan=False))
