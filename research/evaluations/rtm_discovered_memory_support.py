"""Diagnose sensitivity to intervention support and compare actual target checks."""

import argparse
from contextlib import closing
import json
from pathlib import Path
from statistics import mean
from time import monotonic

from rtm_discovered_learned_memory import episode, policy_source
from rtm_model.qwen import PersistentRTM


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    args = parser.parse_args()
    start = monotonic()
    model = PersistentRTM.load(args.checkpoint, args.weights, scope="discovered-support-330", warmup=False)
    with closing(policy_source()) as db:
        rows = [episode(model, db, number, diagnose=True) for number in range(24)]
    reports = {}
    for name, selected in (("shared", rows[:12]), ("different_targets", rows[12:])):
        reports[name] = {"same_holdout": {arm: mean(row["scores"][arm]["brier"] for row in selected)
                                          for arm in ("learned", "sparse", "without_joint", "shared_exact")},
                         "new_combination_after_target_probes": {arm: mean(row["target_probes"]["scores"][arm]["brier"] for row in selected)
                                                                for arm in ("learned", "direct")}}
    shift = reports["shared"]["same_holdout"]
    passed = (shift["learned"] - shift["sparse"] >= .10
              or all(item["new_combination_after_target_probes"]["learned"] <= .10 for item in reports.values()))
    print(json.dumps({"run": 330, "decision": "diagnosis-supported" if passed else "unresolved", "seconds": monotonic()-start,
                      "reports": reports, "approved_customer_cases": 0, "rows": rows}, indent=2))


if __name__ == "__main__":
    main()
