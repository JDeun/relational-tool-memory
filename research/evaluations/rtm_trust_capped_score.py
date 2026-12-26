"""R1364. Compare capped and unbounded recovery with identical inputs."""

import sys

import numpy as np
import rtm_trust_capped as cap
import torch

t, b, old, name = cap.t, cap.b, cap.old.old, cap.PRIMARY
LOCK = "aade74c1a0257ac6817937001683e65bf69ed25747e7f180831c5ac17b177eee"


def weak(raw, pred, reference, y, sl):
    a = {k: np.asarray(x)[sl] for k, x in raw.items()}
    mask = a["base"] < 0.01
    assert mask.any()
    out = {}
    for k, z in (("nested", reference), (name, pred)):
        loss = (z.ravel() - y.ravel()) ** 2
        high = mask & (a[k] >= 0.1)
        out[k] = {
            "weak": int(mask.sum()),
            "n": int(high.sum()),
            "brier": float(loss[mask].mean()),
            "highBrier": float(loss[high].mean()) if high.any() else None,
        }
    assert out[name]["n"] == 0
    return out


def report():
    doc = b.fresh.read(cap.PATH)
    assert t.digest(doc) == LOCK and doc == cap.prepare()
    nested = b.fresh.read(cap.old.PATH)
    assert t.digest(nested) == doc["parent"] == cap.prior.LOCK
    direct = b.fresh.read(t.DIRECT)
    internal = b.fresh.read(t.INTERNAL)
    assert t.digest(direct) == old.DIRECT and t.digest(internal) == old.INTERNAL
    recovery, prev, base, inputs, arms = t.rec.load()
    extra = direct["outputs"] | nested["direct"] | doc["direct"]
    assert len(extra) == 245 and not extra.keys() & base["outputs"].keys()
    base["outputs"].update(extra)
    results = {}
    for m, data in doc["models"].items():
        prior = internal["models"][m]
        assert prior["sha256"] == nested["models"][m]["sha256"]
        pred = data["outputs"][name]
        others = {k: v for k, v in data["outputs"].items() if k != name}
        others.update(prior["outputs"])
        others.update(nested["models"][m]["outputs"])
        others.update(
            {"previous_" + k: v for k, v in prev["models"][m]["outputs"].items()}
        )
        others.update(
            {"recover_" + k: v for k, v in recovery["models"][m]["outputs"].items()}
        )
        assert len(others) == 26
        all_arms = {}
        for k, values in arms.items():
            add = {j: np.asarray(q["tool"][k]) for j, q in (extra | others).items()}
            assert len(add) == 271 and not (add.keys() | {name}) & values.keys()
            all_arms[k] = values | add
        summary = t.s.assess(inputs, all_arms, base, name, pred)
        detail = {}
        small = {}
        for k, (_, y, phase) in inputs.items():
            sl = slice(0, 8192) if k == "pairs" else slice(8192, None)
            small[k] = weak(
                data["return"],
                np.array(pred["tool"][k]),
                np.array(others["nested"]["tool"][k]),
                y,
                sl,
            )
            refs = {
                "off": base["base"],
                cap.old.PRIMARY: others[cap.old.PRIMARY],
                "capNoEvent": others["capNoEvent"],
                "capNoLive": others["capNoLive"],
            }
            detail[k] = {
                j: t.rec.r.previous.panel(pred, q, k, y, phase) for j, q in refs.items()
            }
            for j in (cap.old.PRIMARY, "capNoEvent", "capNoLive"):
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
            "weak": small,
        }
        print(m, results[m]["pass"], file=sys.stderr, flush=True)
    return {
        "run": 1364,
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
