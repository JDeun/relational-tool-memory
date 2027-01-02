"""Check preregistered JETTY hypotheses on the device after sealing the grade.

No report, count, per-seed output or case data are exported. Print only
whether each hypothesis holds for both training initializations.
"""

import argparse
import json
from pathlib import Path

from rtm_repair_memodaydory_jetty_digest import audit
from rtm_repair_memodaydory_jetty_grade import SEEDS


def checks(summary):
    if set(summary["seeds"]) != set(SEEDS):
        raise ValueError("Missing seed")
    results = []
    for seed in SEEDS:
        record = summary["seeds"][seed]
        score = record["scores"]

        def roles(arm, form, scores=score):
            return scores[arm]["byForm"][form]["roleCorrect"]

        correction = roles("internal", "correction")
        results.append(
            {
                "mechanism": record["mechanism"],
                "strictAccuracy": record["strictAccuracy"],
                "selection": record["earlyCueAdvantage"],
                "explicitPreserved": roles("internal", "explicit")
                >= roles("direct", "explicit"),
                "correctionBetterThanBoth": correction
                > max(roles("direct", "correction"), roles("wrong", "correction")),
                "softWinsChanged": record["softMinusFixed"]["changed"] > 0,
                "softWinsStable": record["softMinusFixed"]["stable"] > 0,
                "exactDecisionTie": record["criteria"]["foldedDecisions"]
                and score["folded"]["internalGap"] == 0,
                "beatsErased": score["erased"]["internalGap"] > 0,
                "beatsJoint": score["joint"]["internalGap"] > 0,
                "beatsFullRidge": score["full"]["internalGap"] > 0,
                "beatsIndependent": score["independent"]["internalGap"] > 0,
                "beatsMajority": score["majority"]["internalGap"] > 0,
                "beatsUnconditionalWrite": score["always"]["internalGap"] > 0,
                "restored": record["criteria"]["restored"]
                and record["criteria"]["nuisance"],
            }
        )
    verdict = {key: all(r[key] for r in results) for key in results[0]}
    if any(
        verdict[k] != summary[m]
        for k, m in (
            ("mechanism", "mechanism"),
            ("strictAccuracy", "strictAccuracy"),
            ("selection", "earlyCueAdvantage"),
        )
    ) or (verdict["strictAccuracy"] and verdict["exactDecisionTie"]):
        raise ArithmeticError("Inconsistent adoption gate")
    return verdict


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("digests", type=Path)
    ap.add_argument("device", type=Path)
    args = ap.parse_args()
    audit(args.digests, args.device)
    verdict = checks(json.loads((args.device / "summary.json").read_bytes()))
    for name, passed in verdict.items():
        print(name, "PASS" if passed else "FAIL")
