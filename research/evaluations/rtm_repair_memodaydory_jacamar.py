"""JACAMAR. Exact selection bias in five-event histories with optional audits."""

import json
from collections import defaultdict
from fractions import Fraction as Q
from itertools import product

from rtm_repair_memodaydory_spinebill import COST, SIGNS, conditional, source

LAWS = {
    "symmetric": (Q(0), "constant"),
    "constant": (Q(1, 4), "constant"),
    "difference": (Q(1, 4), "difference"),
    "product": (Q(1, 4), "product"),
}
LOGGING = ("random", "history", "agreement", "exclusive")
AUDIT = Q(1, 16)
METHODS = ("observed", "ipw", "audit", "union_ipw")


def propensity(mode, first, sign):
    return {
        "random": Q(1, 2),
        "history": Q(7 if first > 0 else 1, 8),
        "agreement": Q(7 if first == sign else 1, 8),
        "exclusive": Q(first == sign),
    }[mode]


def training(truth, first, mode, method):
    """Integrate training observations at fixed H. No test outcomes are used."""
    audit = AUDIT if method in ("audit", "union_ipw") else Q(0)
    log_rate = unsupported_log = unsupported_used = total = moment = Q(0)
    for sign in SIGNS:
        mass = (1 + truth * sign) / 2
        log = propensity(mode, first, sign)
        union = log + (1 - log) * audit
        include = {"observed": log, "ipw": log, "audit": audit, "union_ipw": union}[
            method
        ]
        log_rate += mass * log
        if not log:
            unsupported_log += mass
        if not include:
            unsupported_used += mass
            continue
        # A zero-probability stratum cannot enter the IPW ratio. Its
        # support-only diagnostic is kept out of the full IPW estimate.
        weight = 1 / include if method in ("ipw", "union_ipw") else Q(1)
        total += mass * include * weight
        moment += mass * include * weight * sign
    return moment / total, {
        "logged": log_rate,
        "audit": audit,
        "audit_new": (1 - log_rate) * audit,
        "union": log_rate + (1 - log_rate) * audit,
        "unsupported_log": unsupported_log,
        "unsupported_used": unsupported_used,
    }


def summarize(law, mode, method):
    result = defaultdict(Q)
    for history in product(SIGNS, repeat=5):
        truth = source(history, *LAWS[law])
        estimate, stats = training(truth, history[0], mode, method)
        for field, value in stats.items():
            result[field] += value / 32
        success, buy, _, _ = conditional(truth, estimate)
        result["prior_mse"] += (truth - estimate) ** 2 / 32
        result["success"] += success / 32
        result["buy"] += buy / 32
    result["cost"] = result["buy"] * COST
    result["net"] = result["success"] - result["cost"]
    return result


def report(row, method):
    rates = {
        k: row[k]
        for k in (
            "logged",
            "audit",
            "audit_new",
            "union",
            "unsupported_log",
            "unsupported_used",
        )
    }
    metrics = {k: row[k] for k in ("prior_mse", "success", "buy", "cost", "net")}
    missing = method == "ipw" and bool(row["unsupported_used"])
    return {
        **rates,
        "requires_propensity": method in ("ipw", "union_ipw"),
        "metrics": None if missing else metrics,
        "support_only": metrics if missing else None,
    }


def study():
    results = {}
    average = defaultdict(lambda: defaultdict(lambda: defaultdict(Q)))
    for law in LAWS:
        results[law] = {}
        for mode in LOGGING:
            results[law][mode] = {}
            for method in METHODS:
                row = summarize(law, mode, method)
                results[law][mode][method] = report(row, method)
                for key, value in row.items():
                    average[mode][method][key] += value / len(LAWS)
    results["overall"] = {
        mode: {method: report(row, method) for method, row in methods.items()}
        for mode, methods in average.items()
    }
    return {
        "laws": results,
        "prior_mse_target": "E[S|H]",
        "zero_support": "Full logged IPW is unavailable. The diagnostic renormalizes on supported signs only. With known deterministic agreement, H and nonlogging would themselves reveal S, a different estimator.",
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=str, separators=(",", ":")))
