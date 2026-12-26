"""R1651. Score fixed sign updates without tuning magnitude or expiry on outcomes."""

import sys

import numpy as np
import rtm_trust_sign_rule as rule
import torch

score = rule.trial.score


def report(lock):
    assert rule.b.decoder.sha256_file(rule.PATH) == lock
    with np.load(rule.PATH, allow_pickle=False) as f:
        assert str(f["source"]) == score.LOCK
        names = tuple(f["names"].tolist())
        values = f["predictions"]
        assert len(set(names)) == 45 and values.shape == (45, 128, 64, 4, 2)
    _, y, phase = score.plan.age.controls()["pairs"]
    y, phase = y.reshape(128, 64), phase.reshape(128, 64)
    losses, metrics = {}, {}
    for k, v in zip(names, values, strict=True):
        losses[k], metrics[k] = score.metrics_for(v, y, phase)
    baseline = metrics["off"]

    def direct(k):
        return not k.startswith(tuple(rule.trial.LOCKS))

    refs = [k for k in names if direct(k) or k.endswith(("_block", "_until_check"))]
    assert len(refs) == 30
    rows = {}
    for m in rule.trial.LOCKS:
        k = m + "_sign"
        comparisons = {
            key: score.earlier.prev.study.compare(losses[key] - losses[k], True)
            for key in refs + [m + "_reverse"]
        }
        retention = {
            s: baseline[s] - metrics[k][s] for s in ("cause", "fault", "returned")
        }
        best = min(refs, key=lambda key: metrics[key]["tool"])
        rows[m] = {
            "vs": comparisons,
            "vsZero": retention,
            "best": best,
            "pass": all(comparisons[r]["pass"] for r in refs)
            and min(retention.values()) >= 0,
        }
    return {
        "run": 1651,
        "source": lock,
        "newTargets": 0,
        "pairs": 64,
        "primary": rule.PRIMARY,
        "rows": rows,
        "metrics": metrics,
        "pass": rows["qwen-2b"]["pass"],
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    rule.b.decoder.print_report(report(sys.argv[1]))
