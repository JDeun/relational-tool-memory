"""Repeat the typed epoch comparison with unseen cutoff pairs and probe schedules."""

import json

from rtm_temporal_decimal_instrument import run_experiment


def main():
    report = run_experiment((4, 5, 6))
    typed = [row for row in report["rows"] if row["typed"]]
    controls = [row for row in report["rows"] if not row["typed"]]
    passed = (sum(row["queries"] for row in typed) >= 16
              and all(row["epoch"] == 1 and row["phase"] == "active" and row["wrong"] == 0 and "quota" in row["channels"]
                      and row["correct"] / row["queries"] >= .75 for row in typed)
              and sum(row["confirmed_interventions"] for row in typed) >= 1
              and all(row["confirmed_interventions"] == row["no_receipt_refused"] == row["mismatched_reading_refused"]
                      for row in typed)
              and all(row["epoch"] == 0 and row["phase"] == "unresolved" and row["correct"] == row["wrong"] == 0
                      and "quota" in row["channels"] for row in controls))
    print(json.dumps({"run": 322, "decision": "keep" if passed else "discard", **report}, indent=2))


if __name__ == "__main__":
    main()
