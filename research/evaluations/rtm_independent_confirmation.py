"""Expected reduction in ambiguity under explicit reliability and independence assumptions."""

import json
from itertools import pairwise
from math import comb, isclose
from pathlib import Path

from rtm_internal_readout import print_report


def remaining(accuracy, count):
    """Fraction of prior variance remaining for a binary hidden cause."""
    total = risk = 0.0
    for positive in range(count + 1):
        a = accuracy**positive * (1 - accuracy) ** (count - positive)
        b = (1 - accuracy) ** positive * accuracy ** (count - positive)
        if a + b == 0:
            continue
        mass = 0.5 * comb(count, positive) * (a + b)
        posterior = a / (a + b)
        risk += mass * 4 * posterior * (1 - posterior)
        total += mass
    assert isclose(total, 1, abs_tol=1e-12)
    return risk


def main():
    source = json.loads(Path("research/results/rtm-autoresearch-732-identical-witnesses.json").read_bytes())
    gap = source["meanAcrossStream"]
    assert isclose(gap, sum(s["meanGap"] * s["active"] for s in source["scopes"]) / source["requests"], abs_tol=1e-12)
    rows = {}
    for r in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
        independent = [gap * (1 - remaining(r, n)) for n in range(5)]
        repeated = [gap * (1 - remaining(r, min(n, 1))) for n in range(5)]
        assert independent[0] == 0
        assert isclose(independent[1], gap * (2 * r - 1) ** 2, abs_tol=1e-12)
        assert all(x <= y + 1e-12 for x, y in pairwise(independent))
        assert all(-1e-12 <= v <= gap + 1e-12 for v in independent)
        rows[str(r)] = {
            "independentGain": independent,
            "copiedGain": repeated,
            "neededIndependent": next((i for i, g in enumerate(independent) if g >= 0.002), None),
        }
    print_report(
        {
            "run": 733,
            "counterfactual": True,
            "seal": source["seal"],
            "gap": gap,
            "oneSignalBreakEven": (1 + (0.002 / gap) ** 0.5) / 2,
            "results": rows,
        }
    )


if __name__ == "__main__":
    main()
