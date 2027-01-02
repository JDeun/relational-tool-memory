"""R1305. Test fixed marginal transitions against previous and permuted controls."""

import argparse

import numpy as np
import rtm_trust_execution_score as prev
import rtm_trust_margins as study
import torch


def report(key):
    data = study.b.fresh.read(study.PATH)
    assert study.digest(data) == key and data["source"] == study.LOCK
    inputs, p, _ = prev.controls(study.LOCK)
    primary = study.PRIMARY
    detail = {}
    for name, (_, y, phase) in inputs.items():
        for k, v in data["forecasts"].items():
            kind, mode, fit = k.split("_")
            value = prev.old.prev.origin.shape(np.asarray(v), name)
            if kind == "raw" and fit != "shuffled":
                label = (
                    "joint_" + fit if mode == "none" else "exec_AB_" + fit + "_joint"
                )
                np.testing.assert_allclose(value, p[name][label], rtol=0, atol=1e-12)
            else:
                assert k not in p[name]
                p[name][k] = value
        costs = {k: (v - y) ** 2 for k, v in p[name].items()}
        detail[name] = {}
        for mode in ("none", "AB"):
            for fit in ("linked", "strong", "shuffled"):
                k = f"fixed_{mode}_{fit}"
                ref = (
                    ("joint_" + fit if mode == "none" else "exec_AB_" + fit + "_joint")
                    if fit != "shuffled"
                    else "raw_" + mode + "_shuffled"
                )
                entry = {}
                for label in ("age_both", ref, "fixed_" + mode + "_shuffled"):
                    if k == label:
                        continue
                    d = costs[label] - costs[k]
                    entry[label] = prev.stats.compare(d, name == "pairs") | {
                        "phases": [float(d[phase == i].mean()) for i in range(5)]
                    }
                detail[name][k] = entry
    tool = prev.old.prev.score.evaluate(inputs, p, primary, "age_both")
    safe = all(min(d[primary]["age_both"]["phases"][1:]) >= 0 for d in detail.values())
    relation = all(
        d[primary]["fixed_AB_shuffled"]["bounds"][0] > 0 for d in detail.values()
    )
    return {
        "run": 1305,
        "source": key,
        "newTargets": 0,
        "eligible": False,
        "primary": primary,
        "detail": detail,
        "tool": tool,
        "safe": safe,
        "relation": relation,
        "pass": safe and relation and tool["pass"],
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", required=True)
    study.b.decoder.print_report(report(parser.parse_args().predictions))
