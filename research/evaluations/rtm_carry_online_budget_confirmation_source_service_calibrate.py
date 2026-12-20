"""R5734. Recalibrate input units and event thresholds without refitting weights."""

import numpy as np
import rtm_carry_online_budget_confirmation_source_ci_policy as policy
import rtm_carry_online_budget_confirmation_source_service_data as data

score = policy.score
REG = "c5298371c17cd9685b687295c021de2e30c194fb"
DIGEST = "afa42da01a0cd12aebec409485a97cafbda79c3bff9bc35d810b2570134d0d27"
DEST = score.path(5734, "calibration")
KEYS = ("run", "registration", "metadata", "source", "choice", "workflow")


def records():
    return data.read("calibration", score.path(5734, "calibration_runs"), DIGEST)


def report():
    score.source.prev.verify(score.train.DEST, score.fit.LOCK)
    score.source.prev.verify(policy.FIT, policy.LOCK)
    v, stats = data.materialize("calibration", records(), [])
    with np.load(score.train.RAW) as t:
        stats["overlapTraining"] = len(set(v["head"]) & set(t["head"]))
    v["ageCut"] = float(np.median(v["observations"][:, 4]))
    return {
        "run": 5734,
        "registration": REG,
        "metadata": DIGEST,
        "source": score.fit.LOCK,
        "choice": policy.LOCK,
        "workflow": data.WORKFLOW,
        "window": data.WINDOWS["calibration"],
        "stats": stats,
        "ageCut": v["ageCut"],
        "features": score.train.FEATURES,
    }, v


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    score.source.store_results(*report(), DEST, KEYS)
