"""R1788. Query-dependent relative attention, ordering and registered prior contrasts."""

import json
import sys
from unittest.mock import patch

import numpy as np
import rtm_trust_cause_slot_query_fit as trial
import rtm_trust_cause_slot_score as original
import torch

reader, fit = trial.reader, trial.fit
REFERENCE = "a44085318123ffd7dc0742fec278c40c25ce050cae5dafc383caa6227e956c8b"


def report(lock):
    path = reader.root / "rtm-autoresearch-1785-slots.json"
    assert (
        reader.sha(path) == REFERENCE and reader.sha(trial.original.PATH) == trial.OLD
    )
    prior = json.loads(path.read_bytes())
    assert prior["source"] == trial.OLD
    with patch.object(original.trial, "PATH", trial.PATH):
        result = original.report(lock)
    _, d, _, rows = trial.original.data.inputs()
    _, index, y, valid, groups, _ = original.audit.timing.inputs()
    np.testing.assert_array_equal(index, d[1])
    a = fit.coefficients(index, d[2], groups[1][2]["direct"])
    with (
        np.load(trial.PATH, allow_pickle=False) as f,
        np.load(trial.original.PATH, allow_pickle=False) as old,
    ):
        assert str(f["previous"]) == trial.OLD
        s = f["ratioChanges"]
        assert s.shape == (2, *y.shape)
        for i, v in enumerate((old, f)):
            replay = trial.changes(rows, torch.from_numpy(v["matrix"][0]), bool(i))
            np.testing.assert_array_equal(replay, s[i])
        current = original.audit.losses(f["prob"], y, a)[0]["internal"]
        previous = original.audit.losses(old["prob"], y, a)[0]["internal"]
    assert not s[0].any() and not s[1, index < 2].any()
    counts = original.audit.study.trial.grade.prev.previous.old.earlier.score.draws()

    def describe(mask):
        v = s[1][mask]
        assert len(v) > 0
        return {
            "n": len(v),
            "changed": int((v > 1e-10).sum()),
            "fraction": float(np.mean(v > 1e-10)),
            "median": float(np.median(v)),
            "maximum": float(v.max()),
        }

    odds = describe(index >= 2)
    for name, start in (("usual", 0), ("shifted", 128)):
        ix = np.flatnonzero(valid[start : start + 128]) + start
        panel = result["panels"][name]
        costs = prior["panels"][name]["brier"]
        delta = (previous - current)[ix].reshape(4, 2, 8, 64)
        eligible = (index[ix] >= 2).reshape(delta.shape)
        stats = original.audit.score.compare(delta, np.ones_like(eligible), counts)
        panel["vs1784"] = {k: v - panel["brier"]["internal"] for k, v in costs.items()}
        assert abs(stats["gain"] - panel["vs1784"]["internal"]) < 1e-12
        panel["previousMatched"] = stats
        panel["previousEligible"] = original.audit.score.compare(
            delta, eligible, counts
        )
        panel["relativeOdds"] = describe(
            (index >= 2) & np.isin(np.arange(len(index)), ix)[:, None]
        )
        panel["pass"] = bool(
            panel["pass"]
            and original.audit.score.better(stats)
            and min(panel["vs1784"].values()) >= 0.0005
        )
    return result | {
        "run": 1788,
        "previous": REFERENCE,
        "relativeOdds": odds,
        "predictionHeld": odds["fraction"] > 0.5
        and any(
            v["twoOrMore"]["latest"]["gain"] > 0 for v in result["panels"].values()
        ),
        "pass": all(v["pass"] for v in result["panels"].values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), indent=2, sort_keys=True, allow_nan=False))
