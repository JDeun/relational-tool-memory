"""R9114. Replay the original decisions and verify probability-weighted waits."""

from fractions import Fraction

import numpy as np
import rtm_repair_memodaywaitproof_bound as bound
import rtm_repair_memodaywaitproof_paths as data
from rtm_repair_memodaywaitproof_audit import audit


def verify(raw, plan):
    audit(raw, plan)
    equal = np.testing.assert_array_equal
    total = np.zeros((3, 3, 5), np.int64)
    scale = int(raw["denominator"])
    if scale != 2 * 8**8:
        raise ValueError("Bad path denominator")
    for a, log in enumerate(raw["log"]):
        for ix, row in enumerate(log):
            groups = {}
            for site, change in row:
                groups.setdefault(int(site) // 8, set()).add(int(change))
            good = all(len(v) == 1 for v in groups.values())
            ones = sum(1 in v for v in groups.values())
            changed = int(row[:, 1].sum())
            for h, p in enumerate(map(Fraction, data.base.RATES)):
                ind = p**changed * (1 - p) ** (8 - changed)
                together = p**ones * (1 - p) ** (len(groups) - ones) if good else 0
                prob = (ind + together) / 2
                if Fraction(int(raw["weights"][a, h, ix]), scale) != prob:
                    raise ValueError("Wrong path weight")
                total[a, h] += int(prob * scale) * plan["round"][a, :, ix, -1].astype(
                    np.int64
                )
        bound.check(log, raw["weights"][a, 0], total[a, 0])
    equal(total, plan["total"])
    equal(total / scale, plan["expected"])
    equal(plan["round"][1, :, :, -1], np.repeat([[8], [4], [2], [2], [1]], 256, axis=1))
    equal(
        plan["twice"],
        plan["round"][2, 3, :, -1].min() == 2 and plan["round"][2, 3, :, -1].max() == 2,
    )
    equal(plan["longer"], total[0, 0, 3] > 2 * scale)
    equal(plan["half"], 2 * 3 * scale <= total[0, 0, 2])
    common = []
    for log in raw["log"]:
        sites = set.intersection(*(set(row[:, 0]) for row in log))
        common.append(len(sites))
    return {
        "reproduced": np.array(True),
        "common": np.array(common),
        "expected": total / scale,
    }


def report():
    return {
        "run": 9114,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (9112, 9113)],
        "layout": "Check every path, information-dependent dispatch, identical evidence, unchanged actions, rational mass and bounds. Common counts are the number of addresses guaranteed before any observation.",
    }, verify(data.read(9112), data.read(9113))


if __name__ == "__main__":
    data.io.save(data.file(9114, "verify"), *report())
