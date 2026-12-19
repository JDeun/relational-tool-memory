"""R3368–3372. Compare new cause features to the five matched-order baselines."""

import json

import numpy as np
import rtm_carry_online_budget_cause as study
import rtm_carry_online_budget_order_checks as checks

data = study.data
fit = study.fit
score = study.score
REF = data.root / "rtm-autoresearch-3324-orders.json"
SOURCES = (
    "39c1231033dc51c2d67beab149c1fb2a34003222e4b270c1f28babbbc48b649b",
    "9314e4de22c3610a4d0ec0355cea4dfd09a16c1204a2be2328551db5e0991d7b",
)


def validate():
    d, rows, docs = study.prepare()
    for source, path, doc in zip(SOURCES, study.paths(data.root), docs, strict=True):
        assert data.sha(path) == source
        with np.load(path) as f:
            assert set(f.files) == set(doc)
            for k, v in doc.items():
                np.testing.assert_array_equal(v, f[k])
    # Verify the normalized cause vector is unchanged at re-read time.
    first, last = docs
    restored = first["unique"][first["index"]]
    changed = last["unique"][last["index"]]
    np.testing.assert_array_equal(
        restored[tuple(last["positions"])][:, :8], changed[:, :8]
    )
    np.testing.assert_array_equal(restored.reshape(rows[5:].shape), rows[5:])
    return d, docs


def read(seed, docs):
    path = study.output(seed)
    ref = study.train.output(seed)
    with (
        np.load(path) as z,
        np.load(ref) as original,
        np.load(fit.base.rank.PATH) as rank,
    ):
        assert int(z["seed"]) == seed and str(z["source"]) == fit.prev.LOCK
        assert tuple(z["inputs"]) == SOURCES and z["ordinary"].tolist() == [6, 0]
        np.testing.assert_array_equal(z["order"], original["order"])
        np.testing.assert_array_equal(
            z["order"].ravel(), np.random.default_rng(seed).permutation(2560)
        )
        for k in fit.base.FIT:
            assert z["w_" + k].shape == original["w_" + k].shape
            assert z["loss_" + k].shape == (640,) and np.isfinite(z["loss_" + k]).all()
        audit = []
        rates = []
        for name, doc in zip(study.train.STAGES, docs, strict=True):
            checks.validate_readers(
                z, name, doc["unique"], rank["h"][3] / rank["scale"]
            )
            audit.append(float(z[name + "_audit"].max()))
            assert audit[-1] < 1e-8 and not z[name + "_relationOff"].any()
            values = np.stack([z[name + "_" + k] for k in score.METHODS[:6]])
            assert values.shape == (6, len(doc["unique"])) and np.isfinite(values).all()
            rates.append(1 / (1 + 0.25 * np.exp(-2 * values[:, doc["index"]])))
        first = rates[0]
        second = first.copy()
        second[(slice(None), *docs[1]["positions"])] = rates[1]
        assert (first[5] == 0.8).all() and (second[5] == 0.8).all()
        return first, second, audit


def run():
    assert (
        data.sha(REF)
        == "96db2c3fa0fa041409f79cb4cf353aa0967f52998af46193b6f78014abec170a"
    )
    ref = json.loads(REF.read_text())
    assert tuple(ref["methods"]) == score.METHODS and tuple(ref["seeds"]) == study.SEEDS
    d, docs = validate()
    records = {}
    for seed in study.SEEDS:
        prev = ref["repeats"][str(seed)]
        assert data.sha(study.train.output(seed)) == prev["weights"]
        initial, after, err = read(seed, docs)
        table, _ = score.trial.evaluate(d, initial, after)
        for k, v in table.items():
            np.testing.assert_allclose(
                v[[5, 8, 9]], np.array(prev["rows"][k])[[5, 8, 9]], atol=1e-15, rtol=0
            )
        records[seed] = {
            "weights": data.sha(study.output(seed)),
            "audit": err,
            **score.summarize(table),
        }
    old = ref["average"]
    avg = score.summarize(
        {
            k: np.mean([r["rows"][k] for r in records.values()], axis=0)
            for k in old["rows"]
        }
    )
    wins = {
        k: sum(r["mean"][0] > r["mean"][j] for r in records.values())
        for j, k in enumerate(score.METHODS)
        if j
    }
    by_order = sum(
        r["mean"][0] > ref["repeats"][str(seed)]["mean"][0]
        for seed, r in records.items()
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
        and avg["losses"][0] <= old["losses"][0]
    )
    return {
        "run": 3372,
        "source": data.sha(REF),
        "inputs": SOURCES,
        "methods": score.METHODS,
        "seeds": study.SEEDS,
        "unique": [len(f["unique"]) for f in docs],
        "repeats": records,
        "average": avg,
        "orderWins": wins,
        "overPriorOrders": by_order,
        "overPriorConditions": by_group,
        "pass": passed,
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True, allow_nan=False))
