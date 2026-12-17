"""R1694. Score frozen check-based routes and verify paired upper bounds."""

import json
import sys

import numpy as np
import rtm_trust_cause_route as trial
import torch

limit, seal = trial.limit, trial.seal
BOUND = "c4b53e319ad205b73a527db606f7ff2664a26772e0847ac781f29d2e75773983"


def report(lock):
    assert seal.sha(trial.PATH) == lock
    path = seal.root / "rtm-autoresearch-1692-limit.json"
    assert seal.sha(path) == BOUND
    ref = json.loads(path.read_bytes())
    doc = trial.prepare()
    with np.load(trial.PATH, allow_pickle=False) as f:
        for k, v in doc.items():
            np.testing.assert_array_equal(f[k], v)
    panels = {}
    for name, key, sl, args, valid, p in limit.panels():
        assert str(doc["source"]) == ref["archive"] == key
        items, y, phase, counts = args[0], args[1], args[2], args[4]
        new = dict(zip(doc["names"].tolist(), doc["tool"][:, sl], strict=True))
        new["internal"] = new.pop("internal_latest")
        new["no_relation"] = p["no_relation"]
        controls = {
            ("neutral_internal" if k == "internal" else k): v
            for k, v in p.items()
            if k != "no_relation"
        }
        out = limit.study.prior.evaluate(
            items, y, phase, controls, counts, new, expected=153
        )
        ph = phase[valid]
        masks = {"all": np.ones_like(ph, bool)} | {
            k: ph == i for i, k in enumerate(seal.score.NAMES)
        }
        out["choices"] = {
            mode: {
                k: np.bincount(doc["routes"][i, sl][valid][m], minlength=3).tolist()
                for k, m in masks.items()
            }
            for i, mode in enumerate(trial.MODES)
        }
        for k in limit.KINDS:
            if k == "internal":
                continue
            upper = ref["panels"][name][k]
            for mode in trial.MODES:
                label = "internal" if mode == "latest" else "internal_" + mode
                v = out["brier"][label]
                assert out["brier"][k + "_" + mode] - v <= upper["sameChoice"] + 1e-12
                assert out["brier"]["age_both"] - v <= upper["vsOff"] + 1e-12
        panels[name] = out
    return {
        "run": 1694,
        "source": lock,
        "archive": key,
        "newTargets": 0,
        "primary": "internal_latest",
        "panels": panels,
        "pass": all(p["pass"] for p in panels.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    seal.b.decoder.print_report(report(sys.argv[1]))
