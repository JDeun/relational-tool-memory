"""R9698. Seal all paired, merged and linear readouts before any outcome joins."""

import numpy as np
import rtm_repair_memodayhinge_data as m


def assemble(raw):
    grid = raw["grid"][0]
    radius = raw["rad_grid"]
    if (
        grid.shape != (7, 3, 9, 16, 16)
        or radius.shape != (4, 3, 9, 16, 16)
        or not np.isfinite(grid).all()
        or not np.isfinite(radius).all()
    ):
        raise ValueError("Incomplete response grid")
    merged = radius[0, :, ::4]
    mid = np.broadcast_to(raw["rad_midpoint"], merged.shape).copy()
    mid[:, 1] = merged[:, 1]
    pooled = np.broadcast_to(merged[2], merged.shape)
    return np.stack(
        [
            merged,
            *grid[:, :, ::4],
            radius[1, :, ::4],
            radius[3, :, ::4],
            merged[:, ::-1],
            pooled,
            mid,
            radius[0, :, 2:7:2],
            pooled,
        ]
    )


def report():
    routes = m.read(9695)
    scores = np.stack([assemble(m.read(n)) for n in (9696, 9697)])
    return m.meta(
        9698,
        [9695, 9696, 9697],
        "Model, path, bank, sign, context and item. Prior-only uses its own source. Other arms use the same live evidence. No outcomes.",
        arms=m.ARMS,
    ), {"scores": scores, **{k: routes[k] for k in ("indices", "prior")}}


if __name__ == "__main__":
    m.io.save(m.file(9698, "seal"), *report())
