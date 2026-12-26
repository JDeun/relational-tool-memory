"""R1333. Use the registered tool, activation and recovery checks."""

import numpy as np
import rtm_trust_recovery_read as r
import torch

LOCK = "ea6c83ab48f78e4311599cfafce0043aa152c958e413387528fc31bac7b6db8a"
s, p, b = r.s, r.p, r.b
PRIMARY = "recover_" + r.PRIMARY


def load():
    locked = b.fresh.read(r.PATH)
    assert r.digest(locked) == LOCK and locked == r.prepare()
    prior = b.fresh.read(p.INTERNAL)
    direct = b.fresh.read(p.PATH)
    extra = b.fresh.read(p.prev.PATH)
    assert r.digest(prior) == r.LOCK and r.digest(direct) == r.previous.LOCK
    assert r.digest(extra) == p.limit.SOURCE
    doc, inputs, values = s.controls()
    added = extra["outputs"] | direct["outputs"] | locked["direct"]
    assert len(added) == 75 and not added.keys() & doc["outputs"].keys()
    doc["outputs"].update(added)
    for name, arms in values.items():
        assert not added.keys() & arms.keys()
        arms.update({k: np.asarray(v["tool"][name]) for k, v in added.items()})
    return locked, prior, doc, inputs, values


def report():
    locked, prior, doc, inputs, values = load()
    result = {}
    for m, data in locked["models"].items():
        old = prior["models"][m]["outputs"]
        tests = data["outputs"]
        others = {"previous_" + k: v for k, v in old.items()} | {
            "recover_" + k: v for k, v in tests.items() if k != r.PRIMARY
        }
        assert len(others) == 7
        arms = {}
        for name, table in values.items():
            assert not (others.keys() | {PRIMARY}) & table.keys()
            arms[name] = table | {
                k: np.asarray(v["tool"][name]) for k, v in others.items()
            }
        summary = s.assess(inputs, arms, doc, PRIMARY, tests[r.PRIMARY])
        detail = {}
        for name, (_, y, phase) in inputs.items():
            detail[name] = {
                k: {
                    "vsOff": r.previous.panel(v, doc["base"], name, y, phase),
                    "vsFault": r.previous.panel(v, old["fault"], name, y, phase),
                }
                for k, v in tests.items()
            }
            np.testing.assert_allclose(
                detail[name][r.PRIMARY]["vsOff"]["active"]["phases"],
                summary["active"][name]["arms"][PRIMARY]["phases"],
                atol=1e-12,
                rtol=0,
            )
        guard = all(
            min(
                *u[r.PRIMARY]["vsOff"]["active"]["phases"][1:3],
                *u[r.PRIMARY]["vsOff"]["tool"]["phases"][3:],
            )
            >= 0
            for u in detail.values()
        )
        result[m] = {
            "protection": guard,
            "summary": summary,
            "detail": detail,
            "pass": guard and summary["pass"],
        }
    return {
        "run": 1333,
        "primary": PRIMARY,
        "source": LOCK,
        "newTargets": 0,
        "heldTargets": 12288,
        "models": result,
        "pass": all(v["pass"] for v in result.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report())
