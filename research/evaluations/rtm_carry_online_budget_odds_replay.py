"""Check the new strict timing and scoring against the disclosed R4852 archive."""

import json
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_odds_trial as trial
import torch

f = trial.forecast
old = trial.archived
SOURCE = "8350941a59a876d6cc5d7c95f64e2ba7aaade7d31d6b61bccd55f590e082720a"


def early(i, doc):
    prob, _ = f.inputs(i, doc)
    reports = []
    due = doc["steps"][:, 5] + 2
    live = np.arange(64) >= due[:, None, None]
    for t in range(2):
        total, changed, delta = 0, 0, 0.0
        p = doc["one"][t]
        for original, strict in zip(
            old.changes(doc, t, prob[t]), f.changes(doc, t, prob[t]), strict=True
        ):
            assert not np.where(live, original - strict, 0).any()
            assert not np.where(live, 0, strict).any()
            a, b = p + original, p + strict
            total += int((~live).sum()) * 9 * 45
            changed += int((a != b).sum())
            delta = max(delta, float(abs(a - b).max()))
        reports.append({"earlyCells": total, "changed": changed, "max": delta})
    return reports


def report():
    src = f.ROOT / "rtm-autoresearch-4852-short-odds.json"
    assert f.pred.sha(src) == SOURCE
    reference = json.loads(src.read_text())
    items, key, docs = trial.prior.seal.load()
    head, files, labels = trial.prior.outcomes(items, key)
    assert old.value.pred.sha(old.value.TRIAL) == old.value.LOCK
    origin = json.loads(old.value.TRIAL.read_text())
    assert head == origin["publication"] and key == origin["seal"]
    assert {str(k): v for k, v in files.items()} == origin["sources"]
    records = []
    with patch.object(f, "value", old.value):
        for i, d in enumerate(docs):
            assert reference["inputs"][i] == f.pred.sha(old.value.path(i))
            records.append({**f.commitment(i, d), "preArrival": early(i, d)})
        strict = trial.compare(docs, labels, records, old.SEEDS)
    means = max(
        float(abs(np.array(x["means"]) - reference["means"][k]["means"]).max())
        for k, x in strict["means"].items()
    )
    bounds = max(
        abs(x["lower"] - reference["tests"][k]["lower"])
        for k, x in strict["tests"].items()
    )
    assert strict["decisions"] == reference["decisions"]
    return {
        "source": SOURCE,
        "seeds": old.SEEDS,
        "records": records,
        "maxGainDifference": means,
        "maxBoundDifference": bounds,
        "decisions": strict["decisions"],
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    if not __debug__:
        raise RuntimeError("Assertions required")
    print(json.dumps(report(), indent=2, sort_keys=True, allow_nan=False))
