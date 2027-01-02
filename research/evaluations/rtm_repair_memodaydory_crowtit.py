"""CROWTIT. Require positive leave-one-wiring margins in both report channels."""

import json
from math import fsum

import rtm_repair_memodaydory_groundjay as j

SEEDS = range(7102201, 7102221)
CONTROLS = ("0", "1", "2", "3", "4", "5", "6", "c")
CHANNELS = ("independent", "shared")


def replicated(report):
    n = len(report["seeds"])
    assert n > 1 and len(set(report["seeds"])) == n
    overall = robust = True
    for channel in CHANNELS:
        weighted = report["weighted"][channel]
        for key in CONTROLS:
            row = report["comparisons"][channel][key]
            values = row["per_wiring"]
            assert len(values) == n
            difference = weighted["task"]["net"] - weighted[key]["net"]
            assert abs(fsum(values) / n - difference) < j.g.TOL
            # Remove each whole wiring, retaining its paired conditions together.
            worst = min(fsum(values[:i] + values[i + 1 :]) / (n - 1) for i in range(n))
            assert abs(worst - row["min_leave"]) < j.g.TOL
            overall &= difference > 0
            robust &= worst > 0 and row["min_leave"] > 0
    assert report["passes"] == overall
    return overall and robust


def study():
    out = j.study(SEEDS)
    out["replicated"] = replicated(out)
    return out


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, separators=(",", ":")))
