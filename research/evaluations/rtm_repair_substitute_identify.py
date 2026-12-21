"""R6583. Check the identical observed law and different optimal sign."""

import numpy as np
import rtm_repair_substitute_score as score

io = score.io
PINS = score.PINS
stream = score.stream
DEST = stream.file(6583, "identify")


def report():
    z = io.load(stream.DEST, PINS[6579])
    u = io.load(score.policy.DEST, PINS[6581])
    d = io.load(stream.mass.DEST, PINS[6441])
    v = io.load(stream.mass.previous.score.channel.DEST, PINS[6412])
    h = d["mass"]
    reverse = v["reverse"]
    np.testing.assert_allclose(h, h[:, reverse], rtol=0, atol=1e-14)
    np.testing.assert_allclose(d["delta"].sum(-1), 0, rtol=0, atol=1e-14)
    sign = np.sign(v["part"].sum(-1))
    np.testing.assert_allclose(h @ sign, 0, rtol=0, atol=1e-14)
    p = np.unique(z["rates"])
    # Conditional clean direction given each observed code. A replacement
    # contributes only the unconditional direction mean.
    conditional = np.stack(
        [
            (1 - p[:, None, None]) * d["delta"]
            + p[:, None, None] * d["delta"][:, reverse],
            (1 - p[:, None, None]) * d["delta"]
            + p[:, None, None] * d["delta"].sum(-1)[None, :, None] * h,
        ]
    )
    factor = np.stack([1 - 2 * p, 1 - p])
    error = abs(conditional - factor[:, :, None, None] * d["delta"])
    np.testing.assert_allclose(error, 0, rtol=0, atol=1e-14)
    flags = u["choice"][:, score.policy.FLAGS]
    np.testing.assert_array_equal(flags, np.broadcast_to(flags[:, :, :1], flags.shape))
    higher = np.arange(stream.PATHS) % 2
    index = np.broadcast_to(higher[:, None, None], z["observed"].shape[:-1] + (1,))
    obs = np.take_along_axis(z["observed"], index, axis=-1)[..., 0]
    original = np.take_along_axis(z["clean"], index[None], axis=-1)[..., 0]
    mismatch = (
        (sign[original] != sign[obs]).reshape(4, 2, stream.PATHS, 3, 240).mean((2, 4))
    )
    return {
        "run": 6583,
        "registration": stream.REG,
        "freeze": score.FREEZE,
        "sources": [PINS[i] for i in (6412, 6441, 6579, 6581)],
        "layout": "Known mechanisms F and R by ascending rewrite rates. Coefficients multiply expected clean direction for a given observation. Error from exact marginalization of direction mass. Mismatch frequency on the high-rate source by scenario, population and phase. Flag choices must be identical across all four worlds.",
    }, {"p": p, "factor": factor, "error": error.max(-1), "mismatch": mismatch}


if __name__ == "__main__":
    io.save(DEST, *report())
