"""R1843. Reproduce earlier controls and score both latent cause and actual tool."""

import json
import sys
from unittest.mock import patch

import numpy as np
import rtm_trust_analog_phase as phases
import rtm_trust_analog_supervise as fit
import rtm_trust_analog_tilt_score as prior
import torch

mem, base = fit.mem, prior.base
PRIMARY = "aux_internal_after"
CAUSE = "615ca617e3c3b8f1ba79d603b30fcb3314e90acad0a6e02f15847ee90e987de6"


def risks(inputs, pair, y, e):
    original, old, new = inputs
    values = prior.risks((original, old), pair, y, e)
    for k, v in prior.risks((original, new), pair, y, e).items():
        if k.startswith("tilt_"):
            values["aux_" + k[5:]] = v
    return values


def evaluate(lock):
    path = mem.data.root / "rtm-autoresearch-1840-tilt.json"
    latent = mem.data.root / "rtm-autoresearch-1841-phase.json"
    sha = mem.data.seal.sha
    assert sha(path) == phases.REF and sha(latent) == CAUSE
    assert sha(fit.tilt.PATH) == phases.LOCK and sha(fit.PATH) == lock
    prev = json.loads(path.read_text())["panels"]
    ref = json.loads(latent.read_text())["panels"]
    rows, ytrain = mem.inputs()
    target, key = fit.targets(ytrain)
    counts = phases.grade.source.grade.score.draws()
    with (
        np.load(fit.PATH, allow_pickle=False) as new,
        np.load(fit.tilt.PATH, allow_pickle=False) as old,
    ):
        np.testing.assert_array_equal(new["trainingPhase"], target.numpy())
        assert str(new["training"]) == key

        def verify(f, *args):
            return (
                prior.ORIGINAL_VERIFY(f, *args),
                prior.verify(old, *args),
                prior.verify(new, *args),
            )

        with patch.multiple(base, PRIMARY=PRIMARY, verify=verify, risks=risks):
            doc = base.evaluate(prior.reference.LOCK)
        for key, y, valid, stage in phases.phases():
            s = new[key]
            original = old[key][0, 1]
            for e in phases.grade.RATES:
                j, _ = fit.tilt.causes.joint(rows[key], e)
                for tag, pi in (("mixture", 0.5), ("clean", 1.0), ("corrupted", 0.0)):
                    # Reuse the paired phase routine with the new reader as primary.
                    states = {
                        "weight": np.zeros_like(original),
                        "original": original,
                        "tilt_internal_before": s[0, 0],
                    }
                    states.update(
                        {
                            "tilt_" + arm + "_after": v[1]
                            for arm, v in zip(fit.tilt.ARMS, s, strict=True)
                        }
                    )
                    est = {
                        k: phases.estimate(j, val, e, y, stage, pi)
                        for k, val in states.items()
                    }

                    def translate(k):
                        if k == "original":
                            return "tilt_internal_after"
                        return k.replace("tilt_", "aux_")

                    for i, period in enumerate(("usual", "shifted")):
                        name = key + "_" + period
                        panel = doc["panels"][tag][name][str(e)]
                        active = np.arange(256) // 128 == i
                        diagnosis = {}
                        for label, m in (("matched", valid), ("mismatch", ~valid)):
                            view = panel[label]
                            previous = prev[tag][name][str(e)][label]
                            assert len(view) == len(previous) + 12
                            for k, row in previous.items():
                                assert abs(view[k]["brier"] - row["brier"]) < 1e-12
                            table = phases.panel(
                                est,
                                stage,
                                active & m,
                                {k: view[translate(k)] for k in est},
                                counts,
                            )
                            actual = {translate(k): v for k, v in table.items()}
                            for k in ("weight", "tilt_internal_after"):
                                oldphase = ref[tag][name][str(e)][label][k]
                                assert (
                                    abs(actual[k]["cause"] - oldphase["cause"]) < 1e-12
                                )
                                assert actual[k]["byStage"] == oldphase["byStage"]
                            diagnosis[label] = actual
                        panel["phase"] = diagnosis
                        comp = diagnosis["matched"]
                        main = comp[PRIMARY]["byStage"]
                        zero = comp["weight"]["byStage"]
                        panel["protected"] = all(
                            main[t]["n"] > 0 and main[t]["tool"] <= zero[t]["tool"]
                            for t in ("1", "2")
                        )
    success = doc["passesSubset"] and all(
        v["protected"] for p in doc["panels"]["mixture"].values() for v in p.values()
    )
    return doc | {
        "run": 1843,
        "lock": lock,
        "previous": phases.REF,
        "phaseSource": CAUSE,
        "passesProtected": success,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(evaluate(sys.argv[1]), sort_keys=True, allow_nan=False))
