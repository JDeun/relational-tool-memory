"""R1229–30. Evaluate restart policies and a shared-action hindsight envelope."""

import argparse
import json

import numpy as np
import rtm_trust_restart as study
import torch

past, b, root, digest, plan = study.past, study.b, study.root, study.digest, study.plan
base, earlier, trial = past.base, past.earlier, study.trial
LOCK = "9c78a5c8192f3c68d57a223482be2d7252eba840ea80cace7f4929b5ad277f6c"


def predictions(model, key):
    doc = b.fresh.read(study.PATH)
    assert digest(doc) == LOCK and doc["direct"] == study.DIRECT
    old, raw = study.inputs()
    paths = study.replay(model, key, old, doc["tables"], raw)
    if not model:
        assert paths == doc["predictions"]
    return paths


def adapt(paths):
    slot = trial.prev.data.ORDER.index(("active", 32))
    scores = {}
    for k, s in paths["signals"].items():
        scores[k] = np.zeros((128, len(trial.prev.data.ORDER)))
        scores[k][:, slot] = s
    return paths | {"signals": scores}


def path(model):
    return root / f"rtm-autoresearch-1230-{model}-restarts.json.gz"


def report(model=None, key=None, locked=None):
    doc = b.fresh.read(study.PATH)
    assert digest(doc) == LOCK
    old, raw = study.inputs()
    docs = [
        base.link(None, trial.surf.DIRECT),
        past.link(None, study.DIRECT),
        adapt(predictions(None, study.DIRECT)),
    ]
    if model:
        results = b.fresh.read(path(model))
        assert digest(results) == locked and results == predictions(model, key)
        docs.extend([past.link(model, key), adapt(results)])
    more = b.fresh.read(earlier.prior.PATH)
    ref = json.loads((root / "rtm-autoresearch-1209-predictive.json").read_bytes())
    assert digest(old) == earlier.prev.LOCK and digest(more) == ref["forecasts"]
    _, y, phase = plan.age.controls()["pairs"]
    y, phase = y.reshape(128, 64), phase.reshape(128, 64)
    controls = {}
    for name, rec in ref["arms"].items():
        data = more if name in earlier.prior.NAMES else old
        x = np.array([v[name]["joint"] for v in data["paths"]])
        loss = (x[:, :, :, 1].sum(2) - y) ** 2
        assert abs(loss.mean() - rec["tool"]) < 1e-12
        controls[name] = loss

    scores = base.analyze("active", 32, docs, old, controls, y, phase)
    envelope = {}
    if not model:
        same = np.asarray(old["firstDifference"]["active"]) >= 32
        for rule in study.RULES:
            schedules = [
                study.curves(
                    v["nodes"],
                    doc["tables"][i],
                    rule,
                    old["paths"][i]["active"]["steps"],
                )
                for i, v in enumerate(raw["paths"])
            ]
            envelope[rule] = {
                str(t): study.limit.both(schedules, y[:, 32:], same, t)
                for t in (0.1, 1.0)
            }
            row = scores["arms"]["utility_bilinear_" + rule]
            assert (
                row["vsZero"]["tool"] <= envelope[rule]["0.1"]["tied"]["grid"] + 1e-12
            )
    name = model or "utility_bilinear"

    def suffix(paths, k):
        return (
            np.asarray([row[k]["D"]["p"] for row in paths["paths"]["active_32"]])
            - y[:, 32:]
        ) ** 2

    persistent = suffix(docs[-2], name)
    for rule in study.RULES:
        k = name + "_" + rule
        delta = persistent - suffix(docs[-1], k)
        scores["arms"][k]["vsPersistent"] = earlier.prev.study.compare(
            np.c_[np.zeros_like(delta), delta], True
        )
    return {
        "run": 1230 if model else 1229,
        "model": model,
        "source": LOCK,
        "internal": key,
        "predictions": locked,
        "pairs": 64,
        "newTargets": 0,
        "primary": name + "_restart",
        "envelope": envelope,
        "results": scores,
        "pass": scores["arms"][name + "_restart"]["pass"],
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=trial.internal.MODELS)
    parser.add_argument("--internal")
    parser.add_argument("--locked")
    args = parser.parse_args()
    assert bool(args.model) == bool(args.internal) and (args.model or not args.locked)
    if args.model and not args.locked:
        out = path(args.model)
        assert not out.exists()
        doc = predictions(args.model, args.internal)
        b.fresh.write(out, doc)
        print(digest(doc))
    else:
        b.decoder.print_report(report(args.model, args.internal, args.locked))
