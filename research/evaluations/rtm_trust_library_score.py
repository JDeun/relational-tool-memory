"""R1293. Score the frozen learned transition library against the R1055 controls."""

import argparse

import numpy as np
import rtm_age_active_score as previous
import rtm_age_interactions as stats
import rtm_age_reassess_score as origin
import rtm_trust_library_read as study
import torch

score, b, digest = study.score, study.b, study.digest


def predictions(doc):
    arrays = {}
    for k, v in doc["states"].items():
        z = np.asarray(v)
        assert z.shape == (192, 64, 4, 2) and z.min() >= 0
        np.testing.assert_allclose(z.sum((-1, -2)), 1, rtol=0, atol=1e-10)
        arrays["library_" + k] = z[..., 1].sum(-1).clip(0, 1)
    return arrays


def controls(lock):
    doc = b.fresh.read(study.PATH)
    assert (
        digest(doc) == lock
        and doc["source"] == study.LOCK
        and doc["base"] == score.SOURCE
    )
    study.tables()
    a = predictions(doc)
    _, inputs, p = previous.controls()
    for name, r in p.items():
        np.testing.assert_allclose(
            origin.shape(a["library_frozen"], name), r["age_both"], atol=1e-10, rtol=0
        )
        for k, v in a.items():
            if k != "library_frozen":
                assert k not in r
                r[k] = origin.shape(v, name)
    return inputs, p


def diagnose(inputs, p, keys):
    result = {}
    for name, (_, y, phase) in inputs.items():
        baseline = (p[name]["age_both"] - y) ** 2
        costs = {k: (z - y) ** 2 for k, z in p[name].items()}
        panel = {}
        for k in keys:
            gain = baseline - costs[k]
            by = [float(gain[phase == i].mean()) for i in range(5)]
            panel[k] = {
                "brier": float(costs[k].mean()),
                "phases": by,
                "safe": min(by[1:]) >= 0,
                "vs": {
                    ref: stats.compare(costs[ref] - costs[k], name == "pairs")
                    for ref in (
                        "age_both",
                        "library_pooled",
                        "library_shuffled",
                        "library_linked",
                        "library_strong",
                    )
                    if k != ref
                },
            }
        result[name] = panel
    return result


def report(lock):
    inputs, p = controls(lock)
    primary = "library_linked"
    evals = score.evaluate(inputs, p, primary, "age_both")
    detail = diagnose(inputs, p, [k for k in p["pairs"] if k.startswith("library_")])
    return {
        "run": 1293,
        "source": lock,
        "primary": primary,
        "newTargets": 0,
        "eligible": False,
        "tool": evals,
        "detail": detail,
        "pass": evals["pass"] and all(v[primary]["safe"] for v in detail.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", required=True)
    b.decoder.print_report(report(parser.parse_args().predictions))
