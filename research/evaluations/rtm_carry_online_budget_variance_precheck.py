"""R5255. Replay the new runtime and scorer on the existing R5124 archive only."""

import json
import sys
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_variance_score as score
import rtm_carry_online_budget_wait_trial as prior
import torch

f = score.forecast


def expected(old, arm, mode, i):
    data = old["results"][arm]
    if mode == "first":
        return np.zeros(24)
    if mode in ("F", "odds"):
        return np.array(data["penalized"]["means"]["fixed" if mode == "F" else "odds"])[
            48:
        ]
    name = "internal" if mode == "unpenalized" else mode.removesuffix("Mean")
    branch = "unpenalized" if mode == "unpenalized" else "penalized"
    label = "internal" if mode == "unpenalized" else mode
    return np.array(data["records"][name][2]["scores"][branch][label][i])


def report():
    entries, key, docs = prior.seal.load()
    archive = json.loads((f.ROOT / "rtm-autoresearch-5124-wait-trial.json").read_text())
    assert key == archive["seal"]
    with prior.trial_context():
        head, files, labels = prior.prior.outcomes(entries, key)
    assert (
        head == archive["publication"]
        and {str(k): v for k, v in files.items()} == archive["sources"]
    )
    old = json.loads(f.WEIGHTS.read_text())
    panels = []
    series = []
    peak = prefix = 0.0
    live = f.value.REG
    with patch.object(f, "value", prior.forecast.value):
        for i, (doc, pair) in enumerate(zip(docs, labels, strict=True)):
            values = prior.forecast.duration.verify(i)
            record = f.commitment(i, doc, values)
            panel, jack = score.evaluate(i, doc, pair, record, values)
            for a, arm in enumerate(f.CANDIDATES):
                for m, mode in enumerate(f.METHODS):
                    if mode in ("F", "odds"):
                        continue
                    actual = [
                        panel["rows"][k.split("/", 1)[1]]["means"][a][m]
                        for k in old["keys"][48:]
                    ]
                    err = float(abs(expected(old, arm, mode, i) - actual).max())
                    assert err < 1e-12, (arm, mode, i, err)
                    peak = max(peak, err)
            prefix = max(prefix, record["prefixMax"])
            panels.append(panel)
            series.append(jack)
            print(i, peak, prefix, file=sys.stderr, flush=True)
    result = score.aggregate(panels, series)
    for a, arm in enumerate(f.CANDIDATES):
        for mode in ("F", "odds"):
            actual = [
                result["means"][k.split("/", 1)[1]]["means"][a][f.METHODS.index(mode)]
                for k in old["keys"][48:]
            ]
            peak = max(peak, float(abs(expected(old, arm, mode, 0) - actual).max()))
    assert peak < 1e-12
    json.dumps(result, allow_nan=False)
    return {
        "archive": key,
        "registration": live,
        "weights": f.LOCK,
        "boundaries": f.CUT_LOCK,
        "peak": peak,
        "prefix": prefix,
        "replayed": 4 * 24 * 3 * 11 + 24 * 3 * 2,
        "comparisons": len(result["tests"]),
        "maxJackknifeError": max(p["maxError"] for p in panels),
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    print(json.dumps(report(), indent=2, sort_keys=True, allow_nan=False))
