"""R3130–3132. Evaluate fixed robust tables, then audit joint oracle feasibility."""

import json
import sys

import numpy as np
import rtm_carry_online_current_increment_robust as fit
import torch

score, b, train = fit.score, fit.b, fit.train
TABLE = score.TABLE.with_name("rtm-autoresearch-3129-robust.json")
PREVIOUS = score.TABLE.with_name("rtm-autoresearch-3124-table-score.json")


def extract(record, size):
    fields = np.zeros((2, 24, size))
    target = []
    for i, row in enumerate(record["constraints"]):
        target.append(row["target"])
        for j, a, q in row["entries"]:
            assert fields[1, i, j] == 0 and q >= 0
            fields[:, i, j] = a, q
    return fields[0], fields[1], np.array(target)


def evaluate(doc, ref):
    _, data, y, masks, steps, flips = b.delay.load(ref["timing"])
    with np.load(score.frozen.data.PATH) as f:
        verified = f["verified"]
    results = {}
    for level, table in doc["tables"].items():
        weights = level, np.array(table["fractions"])
        results[level] = score.score(data, y, masks, steps, flips, verified, weights)
        for tag, row in results[level]["rows"].items():
            for k in score.NAMES:
                assert (
                    row[k + "-original"] == ref["results"]["original"]["rows"][tag][k]
                )
    return results


def joint(doc, source):
    assert (
        train.trial.seal.sha(
            train.strength.SOURCE.with_name("rtm-autoresearch-3116-strength.json")
        )
        == source
    )
    test = json.loads(
        train.strength.SOURCE.with_name(
            "rtm-autoresearch-3116-strength.json"
        ).read_text()
    )
    assert train.trial.seal.sha(train.strength.SOURCE) == test["source"]
    coarse = json.loads(train.strength.SOURCE.read_text())
    result = {}
    for level, size in train.LEVELS.items():
        a, q, c = extract(doc["tables"][level], size)
        if level == "support":
            r = coarse["results"][level]["noExtra"]
            held = [np.array(r[k]) for k in ("linear", "penalty", "target")]
        else:
            held = extract(test["results"][level]["noExtra"], size)
        assert test["keys"] == coarse["keys"]
        index = [test["keys"].index(k) for k in doc["keys"]]
        rows = [
            np.concatenate([v, t[index]]) for v, t in zip((a, q, c), held, strict=True)
        ]
        model = b.solve(*rows, limit=1500)
        result[level] = model
    return result


def report(lock, prior, source):
    assert train.trial.seal.sha(TABLE) == lock
    assert train.trial.seal.sha(PREVIOUS) == prior
    doc = json.loads(TABLE.read_text())
    ref = json.loads(PREVIOUS.read_text())
    assert doc["source"] == ref["source"]
    results = evaluate(doc, ref)
    oracle = joint(doc, source)
    return {
        "run": 3132,
        "source": lock,
        "comparison": prior,
        "oracleSource": source,
        "results": results,
        "jointOracle": oracle,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(*sys.argv[1:]), sort_keys=True, allow_nan=False))
