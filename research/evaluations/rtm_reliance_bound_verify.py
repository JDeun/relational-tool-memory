"""R5950. Verify native outcomes are one attainable assignment in each bound."""

import numpy as np
import rtm_identifier_verify as replay
import rtm_reliance_bound as b
import rtm_reliance_score as score

p = b.plan


def check(r, bound):
    matching = (r["truth"][:, None, :] == bound["hypothesis"]).all(-1)
    np.testing.assert_array_equal(matching.sum(1), 1)
    actual = np.einsum("marwth,th->marwt", bound["cost"], matching)
    np.testing.assert_allclose(actual, r["tool"][:, :, 0], rtol=0, atol=1e-12)
    d = r["delta"][:, :, 0]
    if np.any(d > bound["upper"] + 1e-12) or np.any(d < bound["lower"] - 1e-12):
        raise ArithmeticError("Native results escaped attainable interval")
    return actual.size


def main():
    _, bound = b.report()
    replay.compare(b.DEST, p.PINS[5949], bound)
    r = p.io.load(score.DEST, p.PINS[5947])
    print("Native assignment matches", check(r, bound), "precommitted tool costs.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    main()
