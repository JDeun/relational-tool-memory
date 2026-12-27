"""Independent replication of the choice between two inspectors."""

import json

import rtm_repair_memodaydory_stonecurlew as s

SEEDS = range(7103401, 7103421)


def verified(report):
    for price in ("1", "2"):
        checks = report["comparisons"][price]
        assert len(checks) == 30
        rare = report["laws"]["---"][price]
        if rare["both"]["hits"] <= rare["local"]["hits"]:
            return False
        if (
            not report["passes"][price]
            or min(row["min_leave"] for row in checks.values()) <= 0
        ):
            return False
    return True


def study():
    out = s.study(SEEDS)
    out["replicated"] = verified(out)
    return out


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, separators=(",", ":")))
