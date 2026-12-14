"""Test active schema discovery after a provisional change survives delayed rechecks."""

import json
import signal
from statistics import mean

from rtm_temporal_delayed_recheck import trial


def main():
    signal.alarm(180)
    cohorts = {kind: [trial(number, kind, more_evidence=True) for number in range(8)]
               for kind in ("durable", "burst", "stable")}
    durable = cohorts["durable"]
    control, refined = [mean(row[arm]["brier"] for row in durable) for arm in ("delayed", "refined")]
    detected = sum(row["final_state"] == "changed" for row in durable)
    zero_false_changes = all(row["final_state"] == "past" and row["extra_probes"] == 0
                             for row in cohorts["burst"] + cohorts["stable"])
    passed = (detected >= 7 and control - refined >= .07 and zero_false_changes
              and all(row["refined"]["brier"] <= .08 and row["extra_probes"] <= 4 for row in durable))
    print(json.dumps({"run": 265, "decision": "keep" if passed else "discard", "durable_detected": detected,
                      "zero_false_changes": zero_false_changes, "brier": {"delayed": control, "refined": refined},
                      "measured_refinement_calls": sum(row["extra_probes"] for row in durable),
                      "cohorts": cohorts}, indent=2))


if __name__ == "__main__":
    main()
