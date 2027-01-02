"""R9662. Seal both language panels and the magnitude choices."""

import numpy as np
import rtm_repair_memodaytrustscale_data as m


def report():
    grid = np.stack([m.read(n)["grid"] for n in (9660, 9661)], axis=1)
    if (
        grid.shape != (2, 2, 7, 3, 9, 16, 16)
        or grid.dtype != np.float32
        or not np.isfinite(grid).all()
    ):
        raise ValueError("Missing combinations")
    return m.meta(
        9662,
        [9659, 9660, 9661],
        "Primary and replication panel by backbone, path, bank, strength, context, item. Indices encode bank and signed strength without target outcomes.",
        arms=m.ARMS,
    ), {"scores": grid, "indices": m.read(9659)["indices"]}


if __name__ == "__main__":
    m.io.save(m.file(9662, "seal"), *report())
