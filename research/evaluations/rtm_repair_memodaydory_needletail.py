"""NEEDLETAIL. Independent WOODCREEPER replication with paired wiring deletion."""

import json

import rtm_repair_memodaydory_woodcreeper as c

SEEDS = range(7101301, 7101321)
CONTROLS = ("never", "always", "identify")


def margins(values):
    """Each omission removes the same wiring under all eight device laws."""
    assert len(values) > 1
    total = sum(values)
    leave = [total - x for x in values]
    return {
        "per_wiring": values,
        "wins": sum(x > 0 for x in values),
        "total": total,
        "leave_one_out": leave,
        "minimum": min(leave),
        "passes": total > 0 and min(leave) > 0,
    }


def comparison(rows, arm, baseline):
    """Weighted net difference with device-prior weights, not trial counts."""
    values = []
    for condition_set in zip(*(rows[name] for name in c.LABELS), strict=True):
        value = 0.0
        for p, row in zip(c.PRIOR, condition_set, strict=True):
            correct, queries = row[arm]
            other, checks = row[baseline]
            value += float(p) * ((correct - other) - c.PRICE * (queries - checks))
        values.append(value)
    return margins(values)


def study():
    out = c.study(SEEDS)
    rows = out["per_wiring"]
    pairs = [("direct", k) for k in CONTROLS] + [
        ("write", "direct"),
        ("learned", "same"),
    ]
    stats = {}
    for arm, baseline in pairs:
        row = comparison(rows, arm, baseline)
        # All weights and prices are binary fractions.
        assert len(row["per_wiring"]) == len(SEEDS)
        weighted = out["weighted"]
        assert row["total"] == weighted[arm]["net"] - weighted[baseline]["net"]
        if arm != "direct":
            assert all(
                r[arm][1] == r[baseline][1]
                for devices in rows.values()
                for r in devices
            )
            assert (
                row["total"] == weighted[arm]["correct"] - weighted[baseline]["correct"]
            )
        stats[f"{arm}_vs_{baseline}"] = row
    out["wiring_margins"] = stats
    out["replicated"] = out["utility_pass"] and all(
        stats[f"direct_vs_{k}"]["passes"] for k in CONTROLS
    )
    return out


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, separators=(",", ":")))
