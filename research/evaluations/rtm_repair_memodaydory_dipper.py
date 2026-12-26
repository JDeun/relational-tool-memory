"""DIPPER. Audit frozen pre-check forecasts against the simulator distribution.

Bias is forecast minus true gain. Unprefixed gain errors include the copy rule.
TV and negative share use raw forecasts. Port averages weight D,V,K equally,
and false_call and false_skip are unconditional probabilities over histories.
"""

import json
import sys
from fractions import Fraction
from math import fsum
from pathlib import Path

import rtm_repair_memodaydory_ibis as ibis
import rtm_repair_memodaydory_quail as quail

PORTS = ("D", "V", "K")
TOL = 1e-12


def clean(value):
    return 0.0 if abs(value) <= TOL else value


def truth(hw, q, history):
    """Marginalize the unobserved switch before computing Bayes gains."""
    split = quail.history_law(hw, q, history)
    law = {
        b: [a + c for a, c in zip(split[-1][b], split[1][b], strict=True)]
        for b in range(2, 9)
    }
    weight = sum(law[2])
    gains = quail.increments(law)[1:]
    if min(gains) < 0 or (history[-1] and gains[0]):
        raise ArithmeticError("Inconsistent true gain")
    return weight, [g / weight for g in gains]


def diagnostics(rows, gains, linked):
    if len(rows) != 7 or any(
        len(row) != 4 or any(not 0 <= p <= 1 + TOL for p in row) for row in rows
    ):
        raise ValueError("Expected seven nonnegative four-answer rows")
    stop = rows[0]
    if clean(fsum(stop) - 1):
        raise ValueError("Unnormalized stop forecast")
    predicted = []
    ports = {}
    for i, name in enumerate(PORTS):
        minus, plus = rows[1 + 2 * i : 3 + 2 * i]
        if clean(fsum(minus + plus) - 1):
            raise ValueError("Unnormalized port forecast")
        raw = clean(max(minus) + max(plus) - max(stop))
        gain = 0.0 if linked and name == "D" else raw
        predicted.append(gain)
        raw_error = clean(raw - gains[i])
        error = clean(gain - gains[i])
        tv = 0.5 * fsum(
            abs(m + p - s) for m, p, s in zip(minus, plus, stop, strict=True)
        )
        ports[name] = {
            "raw_bias": raw_error,
            "raw_mae": abs(raw_error),
            "bias": error,
            "mae": abs(error),
            "negative": float(raw < 0),
            "tv": clean(tv),
        }
    best_error = clean(max(predicted) - max(gains))
    call = clean(max(predicted) - float(quail.COST)) > 0
    necessary = clean(max(gains) - float(quail.COST)) > 0
    return {
        "ports": ports,
        "best_bias": best_error,
        "best_mae": abs(best_error),
        "false_call": float(call and not necessary),
        "false_skip": float(necessary and not call),
    }


def average(weighted):
    """Use integer event masses as weights, including both possible links."""
    total = sum(w for w, _ in weighted)
    first = weighted[0][1]
    result = {
        key: fsum(w * d[key] for w, d in weighted) / total
        for key in first
        if key != "ports"
    }
    result["ports"] = {
        name: {
            key: fsum(w * d["ports"][name][key] for w, d in weighted) / total
            for key in first["ports"][name]
        }
        for name in PORTS
    }
    for key in first["ports"]["D"]:
        result[key] = fsum(result["ports"][name][key] for name in PORTS) / len(PORTS)
    return result


def condition(hw, q, forecasts):
    laws = [truth(hw, q, h) for h in quail.HISTORIES]
    if sum(w for w, _ in laws) != 16 * q.denominator * 32**6:
        raise ArithmeticError("Incorrect total history weight")
    return {
        name: average(
            [
                (weight, diagnostics(rows, gains, h[-1]))
                for h, (weight, gains), rows in zip(
                    quail.HISTORIES, laws, forecasts[name], strict=True
                )
            ]
        )
        for name in ("mid", "compressed")
    }


def score(device):
    hw = ibis.wiring(device["device"])
    return {
        "device": device["device"],
        "conditions": {
            q: condition(hw, Fraction(q), forecasts)
            for q, forecasts in device["forecasts"].items()
        },
    }


if __name__ == "__main__":
    plover = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    print(
        json.dumps(
            [score(d) for d in plover],
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    )
