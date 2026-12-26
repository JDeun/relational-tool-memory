"""R3388–3392. Score the downside-sensitive loss on the original Brier criterion."""

import json
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_downside as study

base = study.base
data = study.data
score = base.score


def run():
    assert (
        data.sha(study.REF)
        == "f4c9ae0682b3a3fbf6681d6a23cccb8eaaac864cc19582693774e1d43c428e6c"
    )
    ref = json.loads(study.REF.read_text())
    d, x, docs = study.study.prepare()
    for path, digest, doc in zip(
        study.study.paths(data.root), base.SOURCES, docs, strict=True
    ):
        assert data.sha(path) == digest
        with np.load(path) as saved:
            for k, v in doc.items():
                np.testing.assert_array_equal(v, saved[k])
    _, audit = study.batch(d, x)
    repeats = {}
    for seed in study.SEEDS:
        prior = ref["repeats"][str(seed)]
        old = study.study.output(seed)
        assert data.sha(old) == prior["weights"]
        with patch.object(base.study, "output", study.output):
            initial, after, err = base.read(seed, docs)
        with np.load(old) as orig, np.load(study.output(seed)) as current:
            np.testing.assert_array_equal(orig["order"], current["order"])
            np.testing.assert_array_equal(orig["inputs"], current["inputs"])
        table, _ = score.trial.evaluate(d, initial, after)
        for k, v in table.items():
            np.testing.assert_allclose(
                v[[5, 8, 9]], np.array(prior["rows"][k])[[5, 8, 9]], atol=1e-15, rtol=0
            )
        repeats[seed] = {
            "weights": data.sha(study.output(seed)),
            "audit": err,
            **score.summarize(table),
        }
    old = ref["average"]
    avg = score.summarize(
        {
            k: np.mean([r["rows"][k] for r in repeats.values()], axis=0)
            for k in old["rows"]
        }
    )
    wins = {
        k: sum(r["mean"][0] > r["mean"][j] for r in repeats.values())
        for j, k in enumerate(score.METHODS)
        if j
    }
    by_order = sum(
        r["mean"][0] > ref["repeats"][str(seed)]["mean"][0]
        for seed, r in repeats.items()
    )
    by_group = sum(
        v[0] > old["rows"][k][0] for k, v in avg["rows"].items() if k.endswith("/all")
    )
    passed = (
        avg["conditionPass"]
        and all(wins[k] >= 4 for k in score.FOCUS)
        and by_order >= 4
        and by_group >= 5
        and avg["mean"][0] > old["mean"][0]
        and avg["losses"][0] < old["losses"][0]
    )
    return {
        "run": 3392,
        "source": data.sha(study.REF),
        "inputs": base.SOURCES,
        "methods": score.METHODS,
        "seeds": study.SEEDS,
        "zeroPenalty": audit,
        "unique": [len(f["unique"]) for f in docs],
        "repeats": repeats,
        "average": avg,
        "orderWins": wins,
        "overPriorOrders": by_order,
        "overPriorConditions": by_group,
        "pass": passed,
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True, allow_nan=False))
