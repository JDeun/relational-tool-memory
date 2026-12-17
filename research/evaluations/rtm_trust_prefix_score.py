"""R1211–12. Separate the decision to check from interpretation of returned evidence."""

import json

import numpy as np
import rtm_trust_predictive as prior
import rtm_trust_prefix as test
import torch

prev, b, root = test.prev, test.b, test.root
LOCK = "42297cd9f309539df4ebf385cf1f3a5d39be8f5805ae28f44a4c3f8b1c383b16"


def measures(p, r, y, phase):
    assert p.shape == r.shape == phase.shape == y.shape == (128, 64)
    assert p.min() >= 0 and p.max() <= 1 and r.min() >= 0 and r.max() <= 1
    active = np.isin(phase, [1, 2])
    q = (r[active] - (phase[active] == 1)) ** 2
    loss = (p - y) ** 2
    return loss, {
        "tool": float(loss.mean()),
        "cause": float(q.mean()),
        "late": float(loss[:, test.CUT :].mean()),
        "fault": float(loss[phase == 2].mean()),
        "returned": float(loss[phase >= 3].mean()),
    }


def split(a, b, c, d):
    select = ((a - b) + (c - d)) / 2
    predict = ((a - c) + (b - d)) / 2
    np.testing.assert_allclose(select + predict, a - d, atol=1e-14, rtol=0)
    return {
        "selection": prev.study.compare(select, True),
        "interpretation": prev.study.compare(predict, True),
        "interaction": float((b + c - a - d).mean()),
    }


def report():
    raw = b.fresh.read(test.PATH)
    old = b.fresh.read(test.plan.PATH)
    more = b.fresh.read(prior.PATH)
    assert test.digest(raw) == LOCK and test.digest(old) == prev.LOCK == raw["source"]
    ref = json.loads((root / "rtm-autoresearch-1209-predictive.json").read_bytes())
    assert test.digest(more) == ref["forecasts"]
    _, y, phase = test.plan.age.controls()["pairs"]
    y, phase = y.reshape(128, 64), phase.reshape(128, 64)
    losses, stats = {}, {}
    for k in ref["arms"]:
        src = more if k in prior.NAMES else old
        z = np.array([v[k]["joint"] for v in src["paths"]])
        p = z[:, :, :, 1].sum(2)
        c, f = z[:, :, 1:3].sum(3).transpose(2, 0, 1)
        r = np.divide(c, c + f, out=np.full_like(c, 0.5), where=c + f > 0)
        losses[k], stats[k] = measures(p, r, y, phase)
        for metric in ("tool", "cause"):
            assert abs(stats[k][metric] - ref["arms"][k][metric]) < 1e-12
        if k == "original":
            first = p[:, : test.CUT], r[:, : test.CUT]

    def add(key, paths):
        p = np.concatenate([first[0], np.asarray([v["p"] for v in paths])], 1)
        r = np.concatenate([first[1], np.asarray([v["r"] for v in paths])], 1)
        losses[key], stats[key] = measures(p, r, y, phase)
        np.testing.assert_array_equal(
            losses[key][:, : test.CUT], losses["original"][:, : test.CUT]
        )

    add("A", [v["A"] for v in raw["paths"]])
    attribution = {}
    controls = list(losses)
    for name in raw["signals"]:
        for k in "BCD":
            tag = name + "_" + k
            add(tag, [v[name][k] for v in raw["paths"]])
            if name not in test.internal.MODELS:
                controls.append(tag)
        row = split(losses["A"], *(losses[name + "_" + k] for k in "BCD"))
        changed = []
        for path in raw["paths"]:
            a = path["A"]
            m = path[name]
            assert a["steps"] == m["C"]["steps"] and m["B"]["steps"] == m["D"]["steps"]
            n = len(set(a["steps"]) - set(m["D"]["steps"]))
            if not n:
                for x, t in ((a, m["B"]), (m["C"], m["D"])):
                    for j in ("p", "r"):
                        np.testing.assert_allclose(x[j], t[j], rtol=0, atol=1e-10)
            changed.append(n)
        attribution[name] = row | {
            "changedPaths": sum(n > 0 for n in changed),
            "replaced": sum(changed),
        }
    result = {}
    for model in test.internal.MODELS:
        key = model + "_D"
        comparisons = {
            k: prev.study.compare(losses[k] - losses[key], True) for k in controls
        }
        gains = {k: stats["A"][k] - stats[key][k] for k in stats[key]}
        passed = all(v["pass"] for v in comparisons.values()) and all(
            gains[k] >= 0 for k in ("cause", "fault", "returned")
        )
        result[model] = {"pass": passed, "vs": comparisons, "vsOff": gains}
    return {
        "run": [1211, 1212],
        "forecasts": LOCK,
        "profiles": ref["forecasts"],
        "newTargets": 0,
        "paths": 128,
        "pairs": 64,
        "best": min(controls, key=lambda k: stats[k]["tool"]),
        "arms": stats,
        "contribution": attribution,
        "models": result,
        "pass": result["olmo-1b"]["pass"],
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report())
