"""SNAILFISH. Independent replication of a shorter source update interval."""

import json
from fractions import Fraction
from itertools import product

import rtm_repair_memodaydory_wolffish as w
import torch

CHOICES = ("joint4", "joint16", "joint64", "factor4", "recent")
REFERENCE = "joint16"
PRIMARY = "joint4"
RATES = (1 / 12, 11 / 12)


def compare(rows):
    def collect(key):
        results = {}
        for name in CHOICES:
            totals = {
                j: sum(v[key][name][j] for v in rows)
                for j in ("hits", "pair", "cost_units", "net16", "stop", "twice")
            }
            for k in ("hits", "pair", "net16"):
                diffs = [v[key][PRIMARY][k] - v[key][name][k] for v in rows]
                totals[k + "_gain"] = sum(diffs)
                totals[k + "_loo"] = sum(diffs) - max(diffs)
                totals[k + "_wins"] = sum(z > 0 for z in diffs)
            results[name] = totals
        return results

    full = collect("full")
    calls = {
        key: sum(
            (
                r["full"][key]["stop"]
                + r["full"][key]["cost_units"]
                - r["full"][key]["twice"]
            )
            // w.ARMS[key][1]
            for r in rows
        )
        for key in CHOICES
    }
    extra = calls[PRIMARY] - calls[REFERENCE]
    delta = full[REFERENCE]
    price = Fraction(delta["net16_gain"], 16 * extra)
    return {
        "replicated": delta["hits_loo"] > 0
        and delta["net16_loo"] > 0
        and delta["hits_gain"] > 0
        and delta["net16_gain"] > 0,
        "full": full,
        "window": collect("window"),
        "planner_calls": calls,
        "extra_calls": extra,
        "signed_margin_per_extra_call": str(price),
        "strictly_affordable_nonnegative_cost": price > 0,
        "primary_direct_different": sum(r["diff"][PRIMARY] for r in rows),
        "all_direct_different": sum(sum(r["diff"].values()) for r in rows),
    }


def report():
    rows = []
    for i, env in enumerate(w.schedule(2607001, 16)):
        rates = list(product(RATES, repeat=2))[i // 4]
        row = w.study(env, *rates, arms={k: w.ARMS[k] for k in CHOICES})
        # WOLFFISH's row-level direct baseline and fixes are relative to joint16.
        # Only use the per-policy counts and matched direct comparisons here.
        for section in ("full", "window"):
            del row[section]["direct"]
            for arm in row[section].values():
                for key in ("fixed", "lost", "pair_fixed", "pair_lost", "different"):
                    del arm[key]
        rows.append(row)
    return {
        "summary": compare(rows),
        "groups": {str(i // 4): compare(rows[i : i + 4]) for i in range(0, 16, 4)},
        "rows": rows,
        "note": "Primary joint4. Gains use joint4 minus each control. Net16 = hits times 16 less probes. Calls count batches invoking the planner, not runtime. Each direct score is compared against its own matched write. Groups low-low, low-high, high-low, high-high.",
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    with torch.no_grad():
        print(json.dumps(report(), sort_keys=True, allow_nan=False))
