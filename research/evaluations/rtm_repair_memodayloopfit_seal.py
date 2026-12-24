"""R9744. Lock the complete source by bank grids before revealing targets."""

import numpy as np
import rtm_repair_memodayloopfit_data as m


def seal(rows, policy):
    grid = np.stack([r["grid"] for r in rows])
    if (
        grid.shape != (2, 18, 3, 3, 16, 16)
        or grid.dtype != np.float32
        or not np.isfinite(grid).all()
    ):
        raise ValueError("Incorrect reader layout")
    np.testing.assert_array_equal(grid[:, 0], grid[:, 11])
    np.testing.assert_array_equal(grid[:, 10], grid[:, 0, :, ::-1])
    for key in ("indices", "prior"):
        ix = policy[key]
        if ix.shape != (512, 3, 2, 4, 32) or ix.dtype != np.uint8 or ix.max() > 8:
            raise ValueError("Invalid evidence")
        np.testing.assert_array_equal(ix[..., :2, :], ix[..., 2:, :])
    return {"scores": grid, "indices": policy["indices"], "prior": policy["prior"]}


def report():
    return m.meta(
        9744,
        [9739, 9742, 9743],
        "Frozen scores on all signed sources. Prior alone uses its own indices. No labels.",
        arms=m.ARMS,
    ), seal([m.read(n) for n in (9742, 9743)], m.read(9739))


if __name__ == "__main__":
    m.io.save(m.file(9744, "seal"), *report())
