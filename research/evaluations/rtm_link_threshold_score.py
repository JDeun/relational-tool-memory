"""Score thresholded assignments after validating the frozen choices."""

import argparse
import json

import numpy as np
import rtm_link_threshold as trial
import torch

LOCK = "c11249582d20d38d801a4f8bbf493138b37d23d474ce581d8ccc923b15943025"
test, score = trial.test, trial.score


def read(m, lock):
    doc = test.b.fresh.read(trial.archive(m))
    assert test.digest(doc) == lock and doc == trial.prepare(m)
    return doc["rows"]


def report(m=None, lock=None):
    assert bool(m) == bool(lock)
    old, pre = score.controls()
    rows = read(None, LOCK)
    if m:
        rows.update(read(m, lock))
        base = json.loads((test.root / f"rtm-autoresearch-1159-{m}.json").read_bytes())
        old["transfer"] = trial.study.data.previous.read(m, base["forecast"])[m]
    for k in ("linear", "bilinear", "reverse"):
        assert rows[k + "_zero"]["blocks"] == pre[k]["blocks"]
    primary = (m or "bilinear") + "_tuned"
    table = pre | rows
    result = score.comparisons(old, table, primary, set(table) - {primary})
    for k in ("pairs", "mixed"):
        row = result[k]
        a = np.asarray(row["byOrder"][primary])
        b = np.asarray(row["byOrder"]["threshold"])
        wins = int((a - b > 1e-12).sum())
        row.update(winsRefit=wins, passThreshold=wins >= 24)
        row["pass"] = row["delta"] >= 0.02 and wins >= 24
    result["pass"] = all(result[k]["pass"] for k in ("pairs", "mixed"))
    return {
        "run": 1171 if m else 1170,
        "direct": LOCK,
        "model": m,
        "choices": lock,
        "fits": {k: v["fit"] | {"hardLoss": v["hardLoss"]} for k, v in rows.items()},
        "trials": 15360,
        "newTargets": 0,
        **result,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=test.prior.MODELS)
    parser.add_argument("--digest")
    args = parser.parse_args()
    torch.set_num_threads(1)
    test.b.decoder.print_report(report(args.model, args.digest))
