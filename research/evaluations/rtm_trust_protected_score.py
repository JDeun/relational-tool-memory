"""R1323. Same tool and activity gates, with independent fault and recovery checks."""

import argparse
import sys

import numpy as np
import rtm_trust_protected as study
import torch

prev, s, b = study.prev, study.posterior, study.b
LOCK = "2a329bcd9518029c59a3d4f95e90d89d997948d0558c987becb9a95050011e9b"


def panel(pred, ref, name, y, phase):
    def diff(key, target):
        p = np.asarray(pred[key][name])
        q = np.asarray(ref[key][name])
        delta = (q - target) ** 2 - (p - target) ** 2
        return {
            "gain": float(delta.mean()),
            "phases": [float(delta[phase == i].mean()) for i in range(5)],
        }

    return {
        "tool": diff("tool", y),
        "active": diff("active", np.isin(phase, [1, 2]).astype(float)),
    }


def report(key):
    direct = b.fresh.read(study.PATH)
    models = b.fresh.read(study.INTERNAL)
    assert study.digest(direct) == LOCK and direct == study.prepare()
    assert study.digest(models) == key and models == study.internal()
    extra = b.fresh.read(prev.PATH)
    assert study.digest(extra) == study.limit.SOURCE
    doc, inputs, values = s.controls()
    added = extra["outputs"] | direct["outputs"]
    assert len(added) == 35
    doc["outputs"].update(added)
    for name, p in values.items():
        assert not p.keys() & added.keys()
        p.update({k: np.asarray(v["tool"][name]) for k, v in added.items()})
    results = {}
    for model in s.MODELS:
        data = models["models"][model]
        v = data["outputs"]
        others = {k: v[k] for k in ("standard", "negative", "change")}
        controls = {
            name: p | {k: np.asarray(x["tool"][name]) for k, x in others.items()}
            for name, p in values.items()
        }
        assert all(len(controls[k]) == len(values[k]) + 3 for k in values)
        summary = s.assess(inputs, controls, doc, "protect_fault", v["fault"])
        diag = {}
        for name, (_, y, phase) in inputs.items():
            diag[name] = {
                k: {
                    "vsOff": panel(val, doc["base"], name, y, phase),
                    "vsStandard": panel(val, v["standard"], name, y, phase),
                }
                for k, val in v.items()
            }
            row = summary["active"][name]["arms"]["protect_fault"]
            np.testing.assert_allclose(
                row["phases"],
                diag[name]["fault"]["vsOff"]["active"]["phases"],
                atol=1e-12,
                rtol=0,
            )
        guard = all(
            min(
                *sides["fault"]["vsOff"]["active"]["phases"][1:3],
                *sides["fault"]["vsOff"]["tool"]["phases"][3:],
            )
            >= 0
            for sides in diag.values()
        )
        results[model] = {
            "sha256": data["sha256"],
            "protection": guard,
            "summary": summary,
            "detail": diag,
            "pass": guard and summary["pass"],
        }
        print(model, results[model]["pass"], file=sys.stderr, flush=True)
    return {
        "run": 1323,
        "direct": LOCK,
        "internal": key,
        "models": results,
        "newTargets": 0,
        "heldTargets": 12288,
        "pass": all(row["pass"] for row in results.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", required=True)
    b.decoder.print_report(report(parser.parse_args().predictions))
