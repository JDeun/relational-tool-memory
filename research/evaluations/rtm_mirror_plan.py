"""R5929. Symmetrize all calibrated role pairs without changing purchases."""

import numpy as np
import rtm_concordance_plan as plan

REG = "42ff2ad102fafa15d91f713b1482652265125c1a"
DEST = plan.data.prior.file(5929, "mirror-plan")


def transform(p):
    if p.ndim != 4 or p.shape[2:] != (2, 48) or not ((p >= 0) & (p <= 1)).all():
        raise ValueError("Two bounded role probabilities per question required")
    a, b = p[:, :, 0], p[:, :, 1]
    m = 0.5 * (a + (1 - b))
    d = 0.5 * (a + b - 1)
    prob = np.stack([m, 1 - m], axis=2)
    np.testing.assert_allclose(p, prob + d[:, :, None], rtol=0, atol=1e-15)
    np.testing.assert_allclose(a - b, 2 * m - 1, rtol=0, atol=1e-15)
    return {"prob": prob, "offset": d, "square": d**2}


def report():
    src = plan.pins[5926]
    v = plan.io.load(plan.DEST, src)
    result = transform(v["prob"])
    # Do not re-sort the schedule. Floating point noise could break a tie.
    a = v["prob"][:, 0, 0]
    result["sameScale"] = np.stack([a, 1 - a], axis=1)
    result["mask"] = v["mask"]
    result["request"] = v["request"]
    return {
        "run": 5929,
        "registration": REG,
        "source": src,
        "models": plan.p.MODELS,
        "arms": plan.ARMS,
        "rules": plan.policy.RULES,
        "axes": "prob=model,arm,role,question. offset and square=model,arm,question. Original purchase masks.",
    }, result


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    plan.io.save(DEST, *report())
