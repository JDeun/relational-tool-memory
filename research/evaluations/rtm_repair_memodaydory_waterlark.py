"""An unseen change of orientation can reverse the economics of calibration."""

import json

import rtm_repair_memodaydory_stonequail as s


def study():
    m = 4096
    none = m * s.fixed(0)
    rows = []
    for i in (0, 4, 6, 7, 8):
        r = s.Q(i, 8)
        best = s.policy(m, r, r)
        fixed = s.policy(m, s.Q(1), r)
        assert best["total"] <= min(fixed["total"], none)
        assert fixed["count"] == s.policy(m)["count"]
        rows.append({"r": r, "best": best, "fixed": fixed, "none": none})
    assert rows[1]["best"]["count"] == 0
    assert (
        (rows[0]["fixed"]["total"] + rows[-1]["fixed"]["total"]) / 2
        == rows[1]["fixed"]["total"]
        >= none
    )
    return rows


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=str))
