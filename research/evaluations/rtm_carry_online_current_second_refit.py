"""R3192–3194. Evaluate second-choice training against nine fixed comparisons."""

import json
import sys
from unittest.mock import patch

import numpy as np
import rtm_carry_online_current_second_fit as fit
import rtm_carry_online_current_second_transfer as trial
import torch

rep = trial.rep
data = trial.data
model = trial.model
NAMES = (*trial.NAMES, "previous")
SEEDS = (319401, 319402)
PREVIOUS = fit.PATH.with_name("rtm-autoresearch-3186-second-transfer.json")
OLD = "f13ff2ebbdaeb1eec5c7203ac677bce868adc9431328b3c168f8aee7d0af586e"


def load(lock):
    assert fit.model.sha(fit.PATH) == lock and fit.model.sha(model.PATH) == fit.INPUT
    with np.load(fit.PATH) as f, np.load(model.PATH) as ref:
        assert str(f["input"]) == fit.INPUT and str(f["train"]) == fit.TRAIN
        assert f["audit"].max() < 1e-8 and f["ordinary"].tolist() == [6, 0]
        assert not f["relationOff"].any()
        idx = ref["index"]
        raw = {k: f[k][idx] for k in model.KINDS}
        raw["previous"] = ref["internal"][idx]
    return raw


def batches():
    for n, batch, _, _ in rep.development(data.LOCKS[:-1]):
        yield n, batch
    yield 3086, trial.score.load(*trial.PILOT)


def summarize(records, names, seeds):
    controls = tuple(k for k in names if k != "internal")
    five, pilot = records[:-1], records[-1:]
    rows, tests = rep.stats(
        names,
        [("internal", k) for k in controls],
        trial.pooled(five),
        trial.ENVS,
        seeds,
    )
    assert len(tests["contrasts"]) == 4 * len(controls)
    with patch.object(trial, "NAMES", names), patch.object(trial, "CONTROLS", controls):
        results = {
            "five": trial.summary(five, rows),
            "pilot": trial.summary(pilot, trial.single(trial.pooled(pilot))),
        }
    passed = (
        all(
            v["lower"] is not None and v["lower"] > 0
            for v in tests["contrasts"].values()
        )
        and min(results["pilot"]["wins"].values()) == 4
        and all(r["protected"]["internal"] == 20 for r in results.values())
    )
    return {
        **results,
        "tests": tests,
        "seeds": seeds,
        "names": names,
        "pass": passed,
        "draws": rep.DRAWS,
    }


def report(lock):
    raw = load(lock)
    assert fit.model.sha(PREVIOUS) == OLD
    old = json.loads(PREVIOUS.read_text())
    kinds = (*model.KINDS[:-1], "previous", "relationOff")
    records = []
    audit = {}
    for i, (n, batch) in enumerate(batches()):
        assert n == data.RUNS[i]
        with patch.object(model, "KINDS", kinds):
            record = trial.evaluate(batch, {k: v[i] for k, v in raw.items()})
        records.append(record)
        c = record[2]
        prior = np.array(old["audit"][str(n)]["choices"])
        np.testing.assert_array_equal(c[:, :4], prior[:, :4])
        np.testing.assert_array_equal(c[:, -1], prior[:, trial.NAMES.index("internal")])
        audit[n] = {"choices": c.tolist(), "prefix": record[3]}
        print(n, file=sys.stderr, flush=True)
    result = summarize(records, NAMES, SEEDS)
    for group in ("five", "pilot"):
        for tag, row in result[group]["rows"].items():
            prev = old[group]["rows"][tag]["mean"]
            for k in (*trial.score.METHODS, "previous"):
                assert (
                    abs(row["mean"][k] - prev["internal" if k == "previous" else k])
                    < 1e-15
                )
    return {
        "run": 3194,
        "scores": lock,
        "previous": OLD,
        "trials": data.RUNS,
        "audit": audit,
        **result,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(*sys.argv[1:]), sort_keys=True, allow_nan=False))
