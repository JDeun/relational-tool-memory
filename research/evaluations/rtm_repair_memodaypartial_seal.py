"""R9653. Bind responses and six choices to a single lock before scoring."""

import numpy as np
import rtm_repair_memodaypartial_data as m
from rtm_repair_memodaycausesplit_policy import assemble as split
from rtm_repair_memodaycausewrite_policy import assemble as full


def grids(raw):
    return split(full(raw), raw["split_common"], raw["prob"])


def report():
    routes = m.read(9650)
    return m.meta(
        9653,
        [9650, 9651, 9652],
        "Model, path, bank, source, context, question. Indices are R9650 rules. The past-only arm always uses rule 3. Timings use the primary rule.",
        arms=m.ARMS,
        rules=m.RULES,
    ), {
        "scores": np.stack([grids(m.read(n)) for n in (9651, 9652)]),
        "indices": routes["indices"],
    }


if __name__ == "__main__":
    m.io.save(m.file(9653, "seal"), *report())
