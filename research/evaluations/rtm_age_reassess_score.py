"""R1071. Evaluate a locked reliability mixture against all R1063 controls."""

import json

import numpy as np
import rtm_age_reassess as full
import rtm_recheck_curve_score as previous
import torch


def shape(a, name):
    if name == "pairs":
        return a[:128].reshape(2, 2, 4, 8, 64).transpose(0, 2, 3, 1, 4)
    return a[128:].reshape(4, 2, 8, 64)


def revisions(doc):
    w = np.asarray(doc["posterior"])[:, 1:]
    times = np.arange(64)[None, None, :]
    eligible = times >= np.asarray(doc["steps"])[..., None]
    above = (w > 0.5) & eligible
    marked = np.maximum.accumulate(above, axis=-1)
    restored = marked & ~above
    return {
        name: {
            "replies": int(region.size),
            "doubted": int(region.sum()),
            "reinstated": int(restored[sl].any(-1).sum()),
            "lastDoubted": int(above[sl, ..., -1].sum()),
        }
        for name, sl in (("pairs", slice(128)), ("mixed", slice(128, None)))
        for region in [above[sl].any(-1)]
    }


def report():
    doc = full.b.fresh.read(full.PATH)
    assert full.score.digest(doc) == full.LOCK and doc["source"] == full.EVAL
    assert doc["maxGap"] <= 1e-10
    inputs, p = previous.controls()
    ref = json.loads((full.ROOT / "rtm-autoresearch-1063-direct.json").read_bytes())
    assert ref["forecasts"] == previous.FROZEN
    phase_gain = {}
    for name, (earlier, y, phase) in inputs.items():
        a = p[name]
        assert ref[name]["brier"] == {
            k: float(((v - y) ** 2).mean()) for k, v in (earlier | a).items()
        }
        assert not (a.keys() | earlier.keys()) & doc["forecasts"].keys()
        a.update({k: shape(np.asarray(v), name) for k, v in doc["forecasts"].items()})
        phase_gain[name] = {}
        for key in ("age_both", "noise05", "lagTrust", "fixedTrust"):
            delta = (a[key] - y) ** 2 - (a["reassess"] - y) ** 2
            phase_gain[name][key] = [float(delta[phase == i].mean()) for i in range(5)]
    result = full.score.evaluate(inputs, p, "reassess", "age_both")
    return {
        "run": 1071,
        "forecasts": full.LOCK,
        "newTargets": 0,
        "heldTargets": 12288,
        "revisions": revisions(doc),
        "phaseGains": phase_gain,
        **result,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    full.b.decoder.print_report(report())
