"""R1588. Target-informed ceilings for independent interval retention."""

import json

import numpy as np
import rtm_carry_range as trial
import torch

b, root, direct = trial.b, trial.root, trial.review.trial.raw.replay.direct
LOCK = "eccc04e3e1d8083f0f8474358e6e5bcc28094b58125acc1cf416e33a3eb5258c"
OLD = "a2e6ccf1b17dc7b27052acf25a0edb86616bc0723a33e696c3e4f8060227ff13"


def report():
    archive = root / "rtm-autoresearch-1586-preserve.json"
    assert b.decoder.sha256_file(archive) == OLD
    old = json.loads(archive.read_bytes())
    doc = b.fresh.read(trial.PATH)
    assert trial.review.prior.digest(doc) == LOCK and doc["parent"] == old["forecasts"]
    _, base = trial.study.timed.inputs()
    _, _, _, y, _, _ = direct.load()
    assert np.isin(y, [0, 1]).all()
    panels = {}
    for i, k in enumerate(direct.phases.IDS):
        rows = {}
        best = []
        for m, entry in old["models"].items():
            panel = entry["panels"][k]
            value = panel["brier"] + panel["margins"][panel["best"]]
            best.append(value)
            assert (
                abs(panel["gain"] + panel["brier"] - ((base[i] - y[i]) ** 2).mean())
                < 1e-12
            )
        for m, law in doc["models"].items():
            if m in old["models"]:
                ref = old["models"][m]["panels"][k]
                baseline = ref["brier"] + ref["margins"][ref["best"]]
            else:
                baseline = min(best)
            results = {}
            for name, v in (law | {"free": doc["free"]}).items():
                low, high = np.moveaxis(np.array(v[i]), -1, 0)
                assert np.all(low <= base[i] + 1e-12) and np.all(
                    high >= base[i] - 1e-12
                )
                p = np.where(y[i] == 1, high, low)
                err = float(((p - y[i]) ** 2).mean())
                results[name] = {
                    "upper": baseline - err + 1e-12,
                    "vsRemoved": float(((base[i] - y[i]) ** 2).mean() - err + 1e-12),
                    "excluded": bool(baseline - err + 1e-12 < 0.0005),
                }
            assert (
                max(r["upper"] for r in results.values())
                <= results["free"]["upper"] + 1e-12
            )
            rows[m] = {"reference": baseline, "ceilings": results}
        panels[k] = rows
    return {
        "run": 1588,
        "forecasts": LOCK,
        "parent": OLD,
        "panels": panels,
        "heldTargets": y.size,
        "newTargets": 0,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report())
