"""R5765. Open locked public metadata only after both holdout forecasts are pinned."""

import json

import numpy as np
import rtm_carry_online_budget_confirmation_source_covariance_holdout_metrics as metrics
import rtm_carry_online_budget_confirmation_source_covariance_holdout_verify as check

data = check.data
score = check.score
DEST = score.path(5765, "holdout_score")
COMMIT = "255e5aaafcbf402d65f7d2992277a4d74786cae5"
FORECASTS = (
    "1e4871f2e2f26cd88f27cbe998127141980d621de149356f312ee0652d722cc2",
    "bb6bd52f34982a86fbea9b913db9cb6debdd5527a4db0a257bcaff5a4a070842",
)
KEYS = (
    "run",
    "registration",
    "supplement",
    "forecastCommit",
    "forecasts",
    "inputs",
    "arms",
    "required",
    "fields",
    "names",
    "seeds",
    "flows",
    "margin",
    "fee",
    "minimumRows",
    "minimumHours",
)


def forecasts():
    logits = []
    model = {}
    for b, name in enumerate(score.BONES):
        path = score.path(5763 + b, "holdout-" + name)
        score.source.prev.verify(path, FORECASTS[b])
        errors, a = check.verify(name, path)
        meta = score.verify_pair(path)
        logits.append(a)
        model[name] = {
            "numeric": errors,
            "ordinary": meta["live"]["ordinary"],
            "hiddenRows": meta["live"]["hiddenBlockRows"],
            "seconds": meta["seconds"],
            "revision": meta["live"]["revision"],
        }
    return model, np.stack(logits, axis=1)


def report():
    model, values = forecasts()
    meta = score.verify_pair(data.DEST)
    rebuilt, inputs, flows = data.prepare(data.DEST.parent)
    if json.loads(json.dumps(rebuilt)) != {k: v for k, v in meta.items() if k != "raw"}:
        raise ValueError("Metadata replay mismatch")
    with np.load(data.DEST.with_suffix(".npz")) as original:
        for k, v in inputs.items():
            np.testing.assert_array_equal(original[k], v)
    doc = {
        "run": 5765,
        "registration": "845a36c6baf7b6ec6c80be07f15ee509313217d6",
        "supplement": data.REG,
        "forecasts": FORECASTS,
        "forecastCommit": COMMIT,
        "inputs": check.INPUTS,
        "models": model,
        "names": score.BONES,
        "seeds": check.live.SEEDS,
        "flows": data.REPOS,
        "arms": metrics.ARMS,
        "fields": metrics.FIELDS,
        "required": metrics.REQUIRED,
        "fee": score.loss.FEE,
        "margin": score.MARGIN,
        "minimumRows": 100,
        "minimumHours": 12,
        "sources": meta["sources"],
        "stats": meta["stats"],
        "axes": {
            "values": "row model seed arm field",
            "interval": "arm minus hidden loss, arms[1:]",
            "history": "indices of up to 32 earlier completions, descending finish time and run ID",
        },
    }
    raw = {}
    start = 0
    for name in data.REPOS:
        v = flows[name]
        sl = slice(start, start + len(v["y"]))
        section = {k: z[sl] for k, z in inputs.items()}
        part, r = metrics.evaluate(v, values[sl], section, np.asarray(meta["prior"]))
        doc[name] = part
        for k, arr in {**v, **r}.items():
            raw[name + "_" + k] = arr
        start = sl.stop
    if start != len(values):
        raise ValueError("Incomplete scoring")
    doc["originalRuffEligible"] = False
    doc["originalStatus"] = "ineligible: Ruff daily search limit"
    doc["supplementPassed"] = all(doc[k]["passed"] for k in data.REPOS)
    return doc, raw


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    score.source.store_results(*report(), DEST, KEYS)
