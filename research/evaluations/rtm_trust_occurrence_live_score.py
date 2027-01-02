"""R1337. Score both reads against their ablations and all earlier direct controls."""

import sys

import numpy as np
import rtm_trust_occurrence_live as study
import torch

b, rec, s = study.b, study.rec, study.s
DIRECT = "da549e59cb8586a97b74d4bf42e8a1547f2b2c561c8ac691e71cdb3971f8c020"
INTERNAL = "60f9fd97bb410274adba72670d5b3378c0c45efc78483dd0a68f91570de5b385"


def report():
    frozen = b.fresh.read(study.DIRECT)
    signals = b.fresh.read(study.INTERNAL)
    assert study.digest(frozen) == DIRECT and frozen == study.prepare()
    assert study.digest(signals) == INTERNAL and signals == study.internal()
    recovery, old, doc, inputs, values = rec.load()
    direct = frozen["outputs"]
    assert not direct.keys() & doc["outputs"].keys()
    doc["outputs"].update(direct)
    results = {}
    for m, data in signals["models"].items():
        outputs = data["outputs"]
        others = {
            "recover_" + k: v for k, v in recovery["models"][m]["outputs"].items()
        }
        earlier = old["models"][m]["outputs"]
        others.update({"previous_" + k: v for k, v in earlier.items()})
        others.update({k: v for k, v in outputs.items() if k != study.PRIMARY})
        assert len(others) == 14
        arms = {}
        for name, table in values.items():
            additions = {
                k: np.asarray(v["tool"][name]) for k, v in (direct | others).items()
            }
            assert (
                len(additions) == 87
                and not (additions.keys() | {study.PRIMARY}) & table.keys()
            )
            arms[name] = table | additions
        pred = outputs[study.PRIMARY]
        summary = s.assess(inputs, arms, doc, study.PRIMARY, pred)
        diag = {}
        for name, (_, y, phase) in inputs.items():
            refs = {
                "off": doc["base"],
                "fault": earlier["fault"],
                "noLive": outputs["noLive"],
                "noEvent": outputs["noEvent"],
            }
            diag[name] = {
                k: rec.r.previous.panel(pred, v, name, y, phase)
                for k, v in refs.items()
            }
            for k in ("noLive", "noEvent"):
                x = summary["tool"][name]["vs"][k]
                result = x["all"] if name == "pairs" else x
                assert abs(result["gain"] - diag[name][k]["tool"]["gain"]) < 1e-12
        guard = all(
            min(*u["off"]["active"]["phases"][1:3], *u["off"]["tool"]["phases"][3:])
            >= 0
            for u in diag.values()
        )
        results[m] = {
            "protection": guard,
            "pass": guard and summary["pass"],
            "summary": summary,
            "detail": diag,
        }
        print(m, results[m]["pass"], file=sys.stderr, flush=True)
    return {
        "run": 1337,
        "primary": study.PRIMARY,
        "direct": DIRECT,
        "internal": INTERNAL,
        "models": results,
        "newTargets": 0,
        "heldTargets": 12288,
        "pass": all(v["pass"] for v in results.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report())
