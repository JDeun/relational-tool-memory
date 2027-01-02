"""R5920. Replay trust fits, model branches and measured tool costs."""

import numpy as np
import rtm_amplitude_score as score
import rtm_identifier_verify as replay

plan = score.plan
pins = score.pins


def main():
    _, g = plan.gate.report()
    replay.compare(plan.gate.DEST, pins[5915], g)
    _, v = plan.report()
    replay.compare(plan.DEST, pins[5918], v)
    _, r = score.report()
    replay.compare(score.DEST, pins[5919], r)
    for i in range(2):
        raw = score.io.load(
            plan.base.data.prior.file(5916 + i, "attention-" + plan.p.MODELS[i]),
            pins[5916 + i],
        )
        ids = np.argsort(plan.base.data.prior.old.orders()[1]).reshape(-1, 2)
        for arm, active in ((0, 0), (2, 2)):
            out = raw["logits"][np.where(g["take"][i], active, 1), np.arange(224)]
            margin = (out[:, 0] - out[:, 1])[ids]
            np.testing.assert_array_equal(
                (margin[:, 0] - margin[:, 1]) / 2, v["score"][i, arm]
            )
    delta = r["tool"][:, :, 1:] - r["tool"][:, :, :1]
    gain = delta.mean(-1)
    se = delta.std(-1, ddof=1) / np.sqrt(12)
    np.testing.assert_allclose(gain, r["delta"][:, :, 1:], atol=1e-12, rtol=0)
    np.testing.assert_allclose(se, r["se"][:, :, 1:], atol=1e-12, rtol=0)
    np.testing.assert_array_equal(
        (gain >= 0.005) & (gain > 2 * se), r["passes"][:, :, 1:]
    )
    print("Verified both high-amplitude runs, branch selections and nine-way scores.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    main()
