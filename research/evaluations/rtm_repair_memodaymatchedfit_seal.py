"""R9708. Seal matched and transfer answers for exactly the R9695 history."""

import numpy as np
import rtm_repair_memodaymatchedfit_data as m
from rtm_repair_memodayhinge_seal import assemble as reference


def assemble(raw):
    scores = reference(raw)
    pair = raw["pair_grid"]
    if pair.shape != (7, 3, 9, 16, 16) or not np.isfinite(pair).all():
        raise ValueError("Invalid matched pair grid")
    np.testing.assert_array_equal(
        pair[[1, 2, 3, 4, 6]], raw["grid"][0, [1, 2, 3, 4, 6]]
    )
    scores[12] = scores[1]
    scores[1] = pair[0, :, ::4]
    return scores


def report():
    routes = m.prev.read(9695)
    scores = np.stack([assemble(m.read(n)) for n in (9706, 9707)])
    return m.meta(
        9708,
        [9695, 9706, 9707],
        "Model, path, bank, sign, context and item. Matched merged and paired paths with matched X/Z. No outcomes.",
        arms=m.ARMS,
    ), {"scores": scores, **{k: routes[k] for k in ("indices", "prior")}}


if __name__ == "__main__":
    m.io.save(m.file(9708, "seal"), *report())
