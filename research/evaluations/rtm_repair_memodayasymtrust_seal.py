"""R9733. Lock cost-sensitive source decisions and both frozen language grids."""

import numpy as np
import rtm_repair_memodayasymtrust_data as m
from rtm_repair_memodayutility_seal import routes


def choose(old, site, reply, p):
    unique, key = routes(old, site, reply, p)
    bank = unique[key, 0].astype(np.int8)
    cutoff = np.array([0.5, 0.75, 1.0]).reshape((3,) + (1,) * p.ndim)
    source = old[:, None, None, None, :] * np.where(p[None] > cutoff, -1, 1)
    return (bank * 3 + 1 + source).astype(np.uint8)


def report():
    data = m.read(9732)
    ix = choose(data["old"], *(data[k][..., 0, :] for k in ("site", "reply", "prob")))
    # Eight paths have common routing, no past-specific arm in the grid.
    scores = np.stack(
        (
            m.prev.prev.read(9698)["scores"][:, :8],
            m.prev.read(9721)["original_scores"][:, :8],
        )
    )
    return m.meta(
        9733,
        [9698, 9721, 9732],
        "Identical inferred bank in all rules. Signed sources by rule. Frozen first eight scores for two panels and two models. No outcomes.",
        policies=m.POLICIES,
        arms=m.prev.ARMS[:8],
    ), {"indices": ix, "scores": scores}


if __name__ == "__main__":
    m.io.save(m.file(9733, "seal"), *report())
