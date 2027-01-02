"""R1302. Test whether execution supervision helps the same transition estimates."""

import argparse

import numpy as np
import rtm_trust_execution_read as study
import rtm_trust_library_joint_score as old
import torch

BASE = "d562676b61a27125ac3458468ee7c06c1a1da5ee7fc397bacf86b87de81459c9"
b, digest = study.b, study.digest
stats = old.prev.stats


def controls(key):
    data = b.fresh.read(study.PATH)
    assert (
        digest(data) == key
        and data["source"] == study.LOCK
        and len(data["forecasts"]) == 19
    )
    inputs, p, _ = old.controls(BASE)
    keys = list(data["forecasts"])
    for g, r in p.items():
        assert not set(keys) & r.keys()
        for k, v in data["forecasts"].items():
            r[k] = old.prev.origin.shape(np.asarray(v), g)
    return inputs, p, keys


def report(key):
    inputs, p, keys = controls(key)
    primary = study.PRIMARY
    result = old.prev.score.evaluate(inputs, p, primary, "age_both")
    detail = {}
    for name, (_, y, phase) in inputs.items():
        costs = {k: (z - y) ** 2 for k, z in p[name].items()}
        diag = {}
        for k in keys:
            if k == "exec_pooled":
                ref = "library_pooled"
            else:
                _, _, matrix, path = k.split("_")
                ref = ("library" if path == "initial" else path) + "_" + matrix
            vs = {}
            for label in ("age_both", ref):
                delta = costs[label] - costs[k]
                vs[label] = stats.compare(delta, name == "pairs") | {
                    "phases": [float(delta[phase == i].mean()) for i in range(5)]
                }
            diag[k] = {"brier": float(costs[k].mean()), "vs": vs}
        detail[name] = diag
    safe = all(
        min(x[primary]["vs"]["age_both"]["phases"][1:]) >= 0 for x in detail.values()
    )
    return {
        "run": 1302,
        "source": key,
        "primary": primary,
        "newTargets": 0,
        "eligible": False,
        "tool": result,
        "detail": detail,
        "safe": safe,
        "pass": safe and result["pass"],
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", required=True)
    b.decoder.print_report(report(parser.parse_args().predictions))
