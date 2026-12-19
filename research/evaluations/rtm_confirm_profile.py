"""Enumerate a repeated profile check on an independent target-aligned route."""

from math import isclose
from pathlib import Path

import rtm_identical_witnesses as worlds


def evaluate(item):
    a, b, gate, route, target, group, episode, point, seen = item
    if point is None:
        return None
    bit = 1 << point
    witness = int(bool(seen & bit))
    p = worlds.oracle_probability(gate, route, point, (0, 0), group, episode)
    # Faulty original route: confirmation and target now use the same old mask.
    mean = (a + b) / 2
    risk = 0.0
    expected = 0.0
    disagreement = 0.0
    gain = 0.0
    for reply, prob in enumerate((1 - p, p)):
        switched = float(witness == reply)
        weight = 0.5 * (switched + prob)
        if not weight:
            continue
        q = worlds.oracle_probability(gate, route, target, (bit, reply << point), group, episode) if prob else 0.0
        pred = (switched * a + prob * q) / (switched + prob)
        expected += weight * pred
        risk += weight * pred * (1 - pred)
        gain += weight * (pred - mean) ** 2
        disagreement += weight * (witness != reply)
    assert isclose(expected, mean, abs_tol=1e-12)
    assert isclose(gain, mean * (1 - mean) - risk, abs_tol=1e-12)
    return gain, disagreement


def main():
    worlds.torch.set_num_threads(1)
    archive = worlds.budget.fresh.read(Path("research/results/rtm-autoresearch-729-budget-evidence.json.gz"))
    sealed = archive["sealed"]
    assert worlds.digest(sealed) == archive["seal"]
    weights = worlds.budget.decoder.RevisionWeights.load(worlds.budget.decoder.plan.WEIGHTS)
    worlds.budget.verify(sealed, weights, worlds.budget.DYNAMIC)
    table = []
    for name, entries in worlds.records(sealed["data"], weights, describe=True):
        results = [result for row in entries if (result := evaluate(row)) is not None]
        table.append(
            {
                "scope": name,
                "active": len(entries),
                "checks": len(results),
                "gainSum": sum(v[0] for v in results),
                "expectedDisagreements": sum(v[1] for v in results),
            }
        )
    count = sum(v["checks"] for v in table)
    gain = sum(v["gainSum"] for v in table)
    worlds.budget.decoder.print_report(
        {
            "run": 734,
            "seal": archive["seal"],
            "counterfactual": True,
            "scopes": table,
            "checksDuringChange": count,
            "meanGainPerCheck": gain / count,
            "meanAcrossStream": gain / 1024,
            "expectedDisagreements": sum(v["expectedDisagreements"] for v in table),
            "copiedRouteGain": 0.0,
            "meetsValueThreshold": gain / 1024 >= 0.002,
        }
    )


if __name__ == "__main__":
    main()
