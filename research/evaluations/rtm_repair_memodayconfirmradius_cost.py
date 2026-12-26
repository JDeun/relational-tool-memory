"""R9724. Time matched paths within each frozen weight and readout block."""

import numpy as np
import rtm_repair_memodayconfirmradius_data as m
from rtm_repair_memodayconfirmradius_seal import PREFIXES, select, split
from rtm_repair_memodayhinge_cost import compare, schedule


def report():
    policy, grid, flags = map(m.read, (9718, 9721, 9723))
    plan = schedule(policy["indices"])
    for k, v in plan.items():
        np.testing.assert_array_equal(policy[k], v, strict=True)
    groups = [split(m.read(n)) for n in (9719, 9720)]
    out = {}
    for j, p in enumerate(PREFIXES):
        rows = []
        for i, pair in enumerate(groups):
            raw = pair[j // 2]
            timed = select(raw, "odd_") if j % 2 else raw
            rows.append(
                compare(
                    timed,
                    plan,
                    grid[p + "scores"][i],
                    flags[p + "hooks"][i],
                    flags[p + "retained"][i],
                    flags[p + ("both" if j % 2 else "internal")][i],
                )
            )
        out.update({p + k: np.stack([row[k] for row in rows]) for k in rows[0]})
    return m.meta(
        9724,
        [9718, 9719, 9720, 9721, 9723],
        "Five repeats within each training and projection block. Measured two separate calls for active odd readouts. Comparison across different blocks is descriptive.",
    ), out


if __name__ == "__main__":
    m.io.save(m.file(9724, "cost"), *report())
