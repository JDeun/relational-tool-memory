"""R9577. Time the eight amplified paths at their fixed hard source choices."""

import numpy as np
from rtm_repair_memodayboost_plan import plan
from rtm_repair_memodaywriter_cost import compare, targets


def expand(boost, ticks):
    """Align the three measured levels with the R9560 timing interface."""
    if boost.shape != (8, 3, 16, 16) or not np.isin(ticks, (0, 4, 8)).all():
        raise ValueError("Expected eight paths at negative, neutral and positive boost")
    reference = np.zeros((10, 9, 16, 16), dtype=boost.dtype)
    reference[:8, ::4] = boost
    return reference


def report():
    import rtm_repair_memodayboost_data as m

    answers = targets(m.read(9570)["index"], m.read(9571)["truth"][0])
    schedule = plan()
    boost, gates = m.read(9574)["boost"], m.read(9576)
    models = [
        compare(
            m.read(9572 + i),
            schedule,
            expand(boost[i], schedule["tick"]),
            answers,
            gates["hooks"][i],
            gates["superior"][i],
        )
        for i in range(2)
    ]
    return {
        "run": 9577,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9570, 9571, 9572, 9573, 9574, 9576)],
        "arms": m.PATHS,
        "seed": 957201,
        "layout": (
            "Backbone by path, 32 sites of 16 answers at doubled strength. "
            "R9560 elapsed and CPU ms, batch median and p95 ms, extra and total "
            "peak CUDA bytes, correct per second. Efficiency requires R9576 "
            "superiority, valid measurements, at least 10% more correct per "
            "second and no higher extra peak against each direct path 3-7."
        ),
    }, {k: np.stack([row[k] for row in models]) for k in models[0]}


if __name__ == "__main__":
    import rtm_repair_memodayboost_data as m

    m.io.save(m.file(9577, "cost"), *report())
