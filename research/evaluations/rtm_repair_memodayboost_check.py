"""R9578. Independently replay hard source selection and R9561 resource checks."""

import numpy as np
from rtm_repair_memodayboost_plan import plan
from rtm_repair_memodaywriter_check import check

eq = np.testing.assert_array_equal


def schedule(old, prob):
    """Use the sign of the posterior before any rounding of the trust level."""
    if old.shape != (32,) or prob.shape != (2, 32):
        raise ValueError("Expected two twins over 32 addresses")
    tick = np.empty(32, np.uint8)
    for site, prior in enumerate(old):
        flip = prob[site // 16, site]
        if prior not in (-1, 1) or not 0 <= flip <= 1:
            raise ValueError("Invalid source or posterior")
        if flip == 0.5:
            tick[site] = 4
        elif (prior > 0) == (flip < 0.5):
            tick[site] = 8
        else:
            tick[site] = 0
    rng = np.random.default_rng(957201)
    order = np.stack([rng.permutation(8) for _ in range(32)])
    return tick, order


def verify(raw, saved, index, truth, boost, tick, order, hooks, superior):
    # Index the three score levels directly. Retain the recorded ticks for
    # the independent schedule and alignment checks in R9561.
    eq(boost.shape, (8, 3, 16, 16))
    if not np.isfinite(boost).all() or not np.isin(tick, (0, 4, 8)).all():
        raise ValueError("Invalid timing score or hard choice")
    reference = np.take(boost, np.arange(9) // 4, axis=1)
    check(raw, saved, index, truth, reference, tick, order, hooks, superior)


def report():
    import rtm_repair_memodayboost_data as m

    index, bank = m.read(9570)["index"], m.read(9571)
    tick, order = schedule(bank["old"][0], bank["prob"][0, 0, :, 1, 4])
    fixed = plan()
    eq(fixed["tick"], tick)
    eq(fixed["order"], order)
    boost, gates, saved = m.read(9574)["boost"], m.read(9576), m.read(9577)
    for i in range(2):
        verify(
            m.read(9572 + i),
            {k: v[i] for k, v in saved.items()},
            index,
            bank["truth"][0],
            boost[i],
            tick,
            order,
            gates["hooks"][i],
            gates["superior"][i],
        )
    return {
        "run": 9578,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9570, 9571, 9572, 9573, 9574, 9576, 9577)],
        "layout": (
            "Rebuilt the first independent stale DP choices, ordered paths, "
            "both report bits, eight live scores, timings, paired allocation peaks "
            "and five exact throughput comparisons."
        ),
    }, {
        "reproduced": np.asarray(True),
        "valid": saved["valid"],
        "efficient": saved["efficient"],
        "efficientBoth": saved["efficient"].all(),
    }


if __name__ == "__main__":
    import rtm_repair_memodayboost_data as m

    m.io.save(m.file(9578, "check"), *report())
