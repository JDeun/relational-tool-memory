"""R3199–3202. Compare one-review allocations with paired resampling."""

import json
import sys
from unittest.mock import patch

import numpy as np
import rtm_carry_online_current_second_pairs as pair
import torch

study = pair.study
trial = study.trial
rep = pair.rep


def summarize(records, names, seeds):
    with patch.object(rep, "bootstrap", pair.bootstrap):
        doc = study.summarize(records, names, seeds)
    for k, items in (("five", records[:-1]), ("pilot", records[-1:])):
        # The marginal selection probability is not a decision. Compare win matrices.
        del doc[k]["changes"]
        d = np.stack([r[3] for r in items]).mean(0)
        doc[k]["allocationDifference"] = {
            f"{env}/{s}": dict(
                zip(
                    names, d[t, :, i * 64 : (i + 1) * 64].mean(-1).tolist(), strict=True
                )
            )
            for i, env in enumerate(trial.ENVS)
            for t, s in enumerate(trial.SCHEDULES)
        }
    return doc


def report(lock):
    raw = study.load(lock)
    records = []
    audit = {}
    for i, (n, batch) in enumerate(study.batches()):
        assert n == study.data.RUNS[i]
        ids = pair.order(n)
        # Candidate 5 is always the last of the five eligible candidates.
        record = pair.evaluate(batch, ids, {k: u[i, ..., -1] for k, u in raw.items()})
        records.append(record)
        audit[n] = {"ids": ids.tolist(), "marginal": record[2].tolist()}
        print(n, file=sys.stderr, flush=True)
    doc = summarize(records, pair.NAMES, pair.SEEDS)
    return {
        "run": 3202,
        "scores": lock,
        "trials": study.data.RUNS,
        "audit": audit,
        **doc,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(*sys.argv[1:]), sort_keys=True, allow_nan=False))
