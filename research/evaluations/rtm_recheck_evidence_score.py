"""R1001. Quantify stage-specific gains and the effect of deleting one group at a time."""

import argparse
import json

import numpy as np
import rtm_recheck_evidence as task
import torch

b, trial, root, learn = task.b, task.trial, task.root, task.learn


def influence(delta):
    per = delta.mean(-1)
    assert per.shape == (128,)

    def remove(v):
        leave = (v.sum() - v) / (len(v) - 1)
        return {
            "min": float(leave.min()),
            "max": float(leave.max()),
            "flips": int((leave * v.mean() < 0).sum()),
        }

    return {
        "positive": int((per > 1e-12).sum()),
        "negative": int((per < -1e-12).sum()),
        "unchanged": int((np.abs(per) <= 1e-12).sum()),
        "environment": remove(per),
        "block": remove(per.reshape(16, 8).mean(-1)),
    }


def report(model):
    doc = b.fresh.read(task.path(model))
    assert doc == task.prepare(model)
    earlier = b.fresh.read(task.gate.path(model))
    ref = json.loads((root / f"rtm-autoresearch-998-{model}.json").read_bytes())
    assert ref["decisions"] == doc["source"] == trial.digest(earlier)
    score = learn.score
    rows, controls, key = score.replay(learn.PATHS, learn.LOCK)
    assert (
        key
        == json.loads((root / "rtm-autoresearch-921-budget.json").read_bytes())[
            "choices"
        ]
    )
    old = b.fresh.read(root / "rtm-autoresearch-922-choices.json.gz")
    controls.update(
        {
            k: np.asarray(v)
            for k, v in (old["choices"] | earlier["choices"] | doc["choices"]).items()
        }
    )
    errors, _, t, novel, phase = score.results(rows, controls)
    results = {}
    for name in doc["choices"]:
        if name == "afterReverse":
            continue
        row = score.compare(errors, name, "value", novel, t, phase)
        for i, k in enumerate(score.PANELS):
            item = row["panels"][k]
            if name == "strict":
                previous = ref["results"]["whenChange"]["panels"][str(k)]
                assert abs(item["gain"] - previous["gain"]) <= 1e-12
            margins = {
                n: float((err[i] - errors[name][i]).mean())
                for n, err in errors.items()
                if n
                not in (
                    name,
                    "none",
                    "all",
                    "reverse",
                    "single",
                    "afterReverse",
                    "strict",
                )
            }
            if name == "strict":
                margins.pop("whenChange")
            best = min(margins, key=margins.get)
            item.update(
                best=best,
                vsBest=margins[best],
                changes=int(
                    (controls[name] != controls["value"]).reshape(3, 128)[i].sum()
                ),
                influence=influence(errors["value"][i] - errors[name][i]),
            )
            item["pass"] = (
                item["pass"] and margins[best] >= 0.0005 and item["novel"] >= 0
            )
        by = row["phases"]
        row["pass"] = (
            all(v["pass"] for v in row["panels"].values())
            and by["changedRule"] >= 0.001
            and min(
                by[k] for k in ("inspectionFault", "returnedRule", "returnedInspection")
            )
            >= -0.0005
        )
        results[name] = row
    return {
        "run": 1001,
        "model": model,
        "heldTargets": 24576,
        "newTargets": 0,
        "decisions": trial.digest(doc),
        "audit": doc["audit"],
        "results": results,
        "pass": doc["audit"]["robust"] and results["afterChange"]["pass"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=task.engine.MODELS, required=True)
    torch.set_num_threads(1)
    b.decoder.print_report(report(parser.parse_args().model))
