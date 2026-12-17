"""R1361. Compare projected occurrence and active reads to R1337 and ablations."""

import sys

import numpy as np
import rtm_trust_nested as study
import torch

t, b, old, name = study.t, study.b, study.old, study.PRIMARY
LOCK = "479117a10931369e3d427372527471e480a8c0bd4a78808e2911c9f3710a89ee"


def report():
    doc = b.fresh.read(study.PATH)
    assert t.digest(doc) == LOCK and doc == study.prepare()
    direct = b.fresh.read(t.DIRECT)
    internal = b.fresh.read(t.INTERNAL)
    assert t.digest(direct) == old.DIRECT and t.digest(internal) == old.INTERNAL
    recovery, prev, base, inputs, arms = t.rec.load()
    extra = direct["outputs"] | doc["direct"]
    assert len(extra) == 116 and not extra.keys() & base["outputs"].keys()
    base["outputs"].update(extra)
    results = {}
    for m, data in doc["models"].items():
        prior = internal["models"][m]
        assert prior["sha256"] == data["sha256"]
        pred = data["outputs"][name]
        others = {k: v for k, v in data["outputs"].items() if k != name}
        others.update(prior["outputs"])
        others.update(
            {"previous_" + k: v for k, v in prev["models"][m]["outputs"].items()}
        )
        others.update(
            {"recover_" + k: v for k, v in recovery["models"][m]["outputs"].items()}
        )
        assert len(others) == 19
        all_arms = {}
        for k, values in arms.items():
            add = {j: np.asarray(q["tool"][k]) for j, q in (extra | others).items()}
            assert len(add) == 135 and not (add.keys() | {name}) & values.keys()
            all_arms[k] = values | add
        summary = t.s.assess(inputs, all_arms, base, name, pred)
        detail = {}
        for k, (_, y, phase) in inputs.items():
            refs = {
                "off": base["base"],
                t.PRIMARY: others[t.PRIMARY],
                "nestedNoEvent": others["nestedNoEvent"],
                "nestedNoLive": others["nestedNoLive"],
            }
            detail[k] = {
                j: t.rec.r.previous.panel(pred, q, k, y, phase) for j, q in refs.items()
            }
            for j in (t.PRIMARY, "nestedNoEvent", "nestedNoLive"):
                a = summary["tool"][k]["vs"][j]
                row = a["all"] if k == "pairs" else a
                assert abs(row["gain"] - detail[k][j]["tool"]["gain"]) < 1e-12
        guard = all(
            min(*v["off"]["active"]["phases"][1:3], *v["off"]["tool"]["phases"][3:])
            >= 0
            for v in detail.values()
        )
        results[m] = {
            "protection": guard,
            "pass": guard and summary["pass"],
            "summary": summary,
            "detail": detail,
        }
        print(m, results[m]["pass"], file=sys.stderr, flush=True)
    return {
        "run": 1361,
        "forecasts": LOCK,
        "newTargets": 0,
        "heldTargets": 12288,
        "primary": name,
        "models": results,
        "pass": all(x["pass"] for x in results.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report())
