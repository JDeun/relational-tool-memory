"""R9676. Lock measured table lookups before comparing with prior predictions."""

import numpy as np
import rtm_repair_memodayreprice_data as m


def report():
    rows = [m.read(n) for n in (9674, 9675)]
    return m.meta(
        9676,
        [9662, 9673, 9674, 9675],
        "All table and on-demand decision signs. Full scores and measurements locked by input hashes.",
    ), {k: np.stack([row[k] > 0 for row in rows]) for k in ("table", "scores")}


if __name__ == "__main__":
    m.io.save(m.file(9676, "seal"), *report())
