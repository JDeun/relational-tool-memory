"""R9754. Commit all Dory endpoint predictions and history choices before scoring."""

import numpy as np
import rtm_repair_memodaydory_data as m
from rtm_repair_memodaydory_eval import schedule


def seal(routes, raw):
    grid = raw["grid"]
    if (
        grid.shape != (2, len(m.ARMS), 8, 16, 2)
        or grid.dtype != np.float32
        or not np.isfinite(grid).all()
    ):
        raise ValueError("Wrong grid")
    eq = np.testing.assert_array_equal
    eq(raw["order"], schedule())
    eq(grid[:, 5], grid[:, 0, ..., ::-1])
    eq(grid[:, 6], grid[:, 0])
    eq(grid[:, 8], grid[:, 1])
    for key in ("side", "past"):
        choice = routes[key]
        if (
            choice.shape != (512, 3, 2, 4, 32)
            or choice.dtype != np.uint8
            or (choice > 1).any()
        ):
            raise ValueError("Wrong policy")
        eq(choice[..., :2, :], choice[..., 2:, :])
    for key in ("ns", "peak", "baseline", "reserved"):
        if raw[key].shape != (2, 5, 32) or np.any(raw[key] <= 0):
            raise ValueError(key)
    if (raw["peak"] < raw["baseline"]).any() or (raw["reserved"] < raw["peak"]).any():
        raise ValueError("Memory")
    return {"grid": grid, **routes}


def report():
    return m.meta(
        9754,
        [9751, 9753],
        "Sealed source choices and complete endpoints. Only past uses the historical source. No outcome join.",
        arms=m.ARMS,
    ), seal(m.read(9751), m.read(9753))


if __name__ == "__main__":
    m.io.save(m.file(9754, "seal"), *report())
