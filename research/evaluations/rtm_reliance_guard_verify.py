"""R5954. Independently bound the purchase gains and check the original outcomes."""

import numpy as np
import rtm_identifier_verify as replay
import rtm_reliance_gain_audit as audit
import rtm_reliance_guard_score as score

g = score.guard
p = g.p


def gains(v, a):
    errors = []
    for idx in np.ndindex(2, 4, 2):
        i, j, _ = idx
        ctx = g.context(v, i, j)
        rates = a["endRate"][idx]
        drift = g.proposal(ctx, a["reportRate"][idx][0], rates)[0]
        errors.append(
            audit.compare(
                ctx[0],
                ctx[1],
                drift,
                rates,
                a["linear"][idx],
                a["quadratic"][idx],
                a["strength"][idx][0],
                a["gain"][idx][0],
            )
        )
    return max(errors)


def main():
    v = p.io.load(p.DEST, p.PINS[5946])
    for n, module in ((5951, g.prior), (5952, g), (5953, score)):
        replay.compare(module.DEST, p.PINS[n], module.report()[1])
    a = p.io.load(g.DEST, p.PINS[5952])
    error = gains(v, a)
    r = p.io.load(score.DEST, p.PINS[5953])
    raw = p.io.load(g.prior.release.DEST, p.PINS[5947])
    mass = g.policy.trust.worlds()["mass"][1:2]
    # Recover the old scoring path from the new evaluator before interpolation.
    for i, j in np.ndindex(2, 4):
        ctx = g.context(v, i, j)
        selected = v["mask"][i, g.prior.ARMS[j], 0]
        for rule, take in enumerate((selected, np.ones_like(selected))):
            expected = score.evaluate(
                ctx, take, v["estimate"][0], np.ones_like(take), raw["truth"], mass
            )
            np.testing.assert_allclose(
                expected[0],
                raw["tool"][i, g.prior.ARMS[j], 0, rule, 1],
                rtol=0,
                atol=1e-12,
            )
    print(
        "Checked",
        a["gain"][:, :, :, 0].size,
        "robust maxima, error",
        error,
        "and",
        r["tool"].size,
        "tool costs.",
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    main()
