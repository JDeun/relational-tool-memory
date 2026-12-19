"""R1209. Measure cross-query information at equal observation budgets."""

import argparse
import json

import rtm_trust_predictive as test
import torch

plan, b, prev = test.plan, test.b, test.prev


def report(lock):
    raw = b.fresh.read(test.PATH)
    orig = b.fresh.read(plan.PATH)
    assert plan.digest(raw) == lock and raw["source"] == plan.digest(orig) == prev.LOCK
    baseline = json.loads(
        (test.root / "rtm-autoresearch-1207-policy.json").read_bytes()
    )
    assert baseline["forecasts"] == prev.LOCK
    _, y, phase = plan.age.controls()["pairs"]
    y, phase = y.reshape(128, 64), phase.reshape(128, 64)
    losses, arms = {}, {}
    for data, names in ((orig, plan.policy.POLICIES), (raw, test.NAMES)):
        for k in names:
            trace = [r[k] for r in data["paths"]]
            cut = [
                plan.verify(a[k], c[k])
                for a, c in zip(data["paths"][::2], data["paths"][1::2], strict=True)
            ]
            assert cut == data["firstDifference"][k]
            loss, arm = prev.analyze(trace, phase, y, cut)
            if data is orig:
                assert arm == baseline["arms"][k]
            if k != "all":
                assert arm["checks"] == 8
                arms[k], losses[k] = arm, loss
    vs = {}
    for name in test.NAMES:
        contrasts = {}
        for k, ref in losses.items():
            if k == name:
                continue
            gain = ref - losses[name]
            score = prev.study.compare(gain, True)
            fault = float(gain[phase == 2].mean())
            returned = float(gain[phase >= 3].mean())
            cause = arms[k]["cause"] - arms[name]["cause"]
            contrasts[k] = score | {
                "causeGain": cause,
                "fault": fault,
                "returned": returned,
                "phases": [float(gain[phase == i].mean()) for i in range(5)],
                "pass": score["pass"] and cause > 0 and fault >= 0 and returned >= 0,
            }
        vs[name] = contrasts
    coverage = arms["retained"]["coverage"] - arms["original"]["coverage"]
    return {
        "run": 1209,
        "source": prev.LOCK,
        "forecasts": lock,
        "newTargets": 0,
        "arms": arms,
        "vs": vs,
        "coverageGain": coverage,
        "pass": coverage >= 0.05 and all(v["pass"] for v in vs["retained"].values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--digest", required=True)
    b.decoder.print_report(report(parser.parse_args().digest))
