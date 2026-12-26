"""R5951. Exact break-even hazards for the frozen filter on a fixed history law."""

import numpy as np
import rtm_reliance_score as release

p = release.plan
REG = "f70e3d02aa3797a839ea9c45d15d9f2eb3ec5aaa"
DEST = p.data.file(5951, "switch-crossings")
ARMS = (0, 4, 6, 10)


def endpoints(trained, reversed_):
    # At the nominal law, C(1/8)=(7*C(0)+C(1))/8.
    return np.stack([(8 * trained - reversed_) / 7, reversed_], axis=-1)


def crossing(d):
    slope = d[..., 1] - d[..., 0]
    roots = np.divide(
        -d[..., 0], slope, out=np.full(slope.shape, -1.0, dtype=float), where=slope != 0
    )
    return np.where((0 <= roots) & (roots <= 1), roots, -1.0)


def report():
    v = p.io.load(release.DEST, p.PINS[5947])
    tools = np.take(v["tool"], ARMS, axis=1)[:, :, 0]
    bounds = endpoints(tools[:, :, :, 1], tools[:, :, :, 4])
    np.testing.assert_allclose(bounds.mean(-1), tools[:, :, :, 3], rtol=0, atol=1e-12)
    skip = np.take(v["skip"], ARMS, axis=1)
    vs_skip = skip[:, :, None, :, None] - bounds
    vs_off = bounds[:, 1:2] - bounds
    candidate = vs_skip.mean(-2)
    relation = vs_off.mean(-2)
    return {
        "run": 5951,
        "registration": REG,
        "source": p.PINS[5947],
        "arms": [p.policy.ARMS[j] for j in ARMS],
        "axes": "bounds=model,arm,rule,tool,h=0 or 1. root=-1 when no unique crossing inside interval.",
    }, {
        "bounds": bounds,
        "skip": skip,
        "saving": candidate,
        "internal": relation,
        "skipRoot": crossing(candidate),
        "offRoot": crossing(relation),
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    p.io.save(DEST, *report())
