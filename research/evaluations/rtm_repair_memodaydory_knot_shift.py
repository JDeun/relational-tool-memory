"""Post-study sensitivity of two frozen KNOT policies to a different environment mix."""

import json
import sys
from fractions import Fraction as F
from pathlib import Path


def crossing(table, metric):
    sign = {"accuracy": 1, "brier": -1}[metric]

    def benefit(regime):
        group = table[regime]
        return sign * (F(group["key"][metric]) - F(group["cue"][metric]))

    gain = benefit("4/5")
    loss = -benefit("1/2")
    if (
        gain != benefit("1/5")
        or gain <= 0
        or loss <= 0
        or (2 * gain - loss) / 3 != benefit("mixture")
    ):
        raise ValueError("Expected symmetric useful cases and one adverse case")
    threshold = gain / (gain + loss)
    if (1 - threshold) * gain != threshold * loss:
        raise ArithmeticError("Nonzero difference at crossing")
    return {
        "benefitWhenRelated": str(gain),
        "lossWhenIndependent": str(loss),
        "independentShareAtTie": str(threshold),
    }


def separation(m):
    z = m * (1 - m)
    return 4 * z**2 / (3 + 4 * z)


def evaluate(summary):
    if not summary["markerEqualsDirect"] or summary["fit"] != ["1/3"] * 3:
        raise ValueError("Changed study")
    scores = summary["population"]
    if scores["0"]["mixture"]["cue"] != scores["0"]["mixture"]["key"]:
        raise ValueError("Missing no-history control")
    checks = [separation(F(k, 9)) for k in range(1, 9)]
    margin = F(9 * min(checks) - max(checks), 16)
    if margin <= 0:
        raise ArithmeticError("Check choice can tie")
    out = {"minimumNeutralChoiceMargin": str(margin), "crossings": {}}
    for n in ("2", "4", "8"):
        out["crossings"][n] = {m: crossing(scores[n], m) for m in ("brier", "accuracy")}
    return out


if __name__ == "__main__":
    print(
        json.dumps(
            evaluate(json.loads(Path(sys.argv[1]).read_text())),
            sort_keys=True,
            indent=2,
        )
    )
