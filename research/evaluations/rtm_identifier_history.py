"""R5858. Enumerate the value of inspecting the mapping for six observed reversals."""

import numpy as np
import rtm_identifier_data as data
import rtm_identifier_filter as branch

REG = "82f5403c112526453f39d3d43b2f6a96e61224c3"
DEST = data.file(5858, "filter")


def report():
    grid = branch.grid()
    v = branch.posterior(grid)
    q, mass = v["q"], v["mass"]
    np.testing.assert_allclose(mass.sum(), 1, atol=1e-14, rtol=0)
    np.testing.assert_allclose(q @ mass, 0.5, atol=1e-14, rtol=0)
    np.testing.assert_allclose(q, 1 - q[::-1], atol=1e-14, rtol=0)
    np.testing.assert_allclose(mass, mass[::-1], atol=1e-14, rtol=0)
    threshold = 0.5 + 0.5 * np.sqrt(0.04 / (q * (1 - q)))
    if not np.all((threshold > 0.5) & (threshold < 1)):
        raise ValueError("Unreachable confidence level")
    return (
        {
            "run": 5858,
            "registration": REG,
            "axes": "chronological binary audit history. state = probability of each of three sources just before next request. threshold = minimum required confidence, strict inequality before applying cap.",
            "marginal": float(q @ mass),
            "residual": float(mass @ (q * (1 - q))),
        },
        {"grid": grid, **v, "threshold": threshold, "strength": 1 - 2 * q},
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    data.io.save(DEST, *report())
