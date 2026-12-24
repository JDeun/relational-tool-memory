"""R9690. Bind synchronized timings and predictions before comparison."""

import numpy as np
import rtm_repair_memodaylazy_data as m


def report():
    rows = [m.read(n) for n in (9688, 9689)]
    return m.meta(
        9690,
        [9662, 9687, 9688, 9689],
        "Fresh, precomputed, and memoized response signs. Full observations pinned by hashes.",
    ), {"scores": np.stack([r["scores"] > 0 for r in rows])}


if __name__ == "__main__":
    m.io.save(m.file(9690, "seal"), *report())
