"""SWIFT freezes one action, observed sign and pair code per event."""

import json
import sys
from itertools import product
from pathlib import Path

HISTORY = {h: i for i, h in enumerate(product(*[(-1, 1)] * 5, (0, 1)))}
FIXED = {"stop": 0, "D": 1, "V": 2, "K": 3}
REGIMES = (*FIXED, "force", "adaptive")


def predict(row, regime, read):
    """The only new evidence comes from a single call after action selection."""
    if regime == "adaptive":
        action = row[0]
    elif regime == "force":
        action = row[1]
        if not action:
            raise ValueError("Forced check cannot stop")
    else:
        action = FIXED[regime]
    if action not in range(4):
        raise ValueError("Invalid action")
    if action:
        sign = read(action)
        if sign not in (-1, 1):
            raise ValueError("Invalid observation")
        answer = row[2 * action + 1 + int(sign > 0)]
        observation = "+" if sign > 0 else "-"
    else:
        observation = "0"
        answer = row[2]
    if answer not in range(4):
        raise ValueError("Invalid pair")
    return f"{action}{observation}{answer}"


def freeze(policies, events):
    """Each path has a string of three-character records in LOON event order."""
    observations = [
        (HISTORY[tuple(event[:6])], lambda action, e=event: e[5 + action])
        for event in events
    ]
    return {
        regime: {
            name: "".join(
                predict(table[index], regime, read) for index, read in observations
            )
            for name, table in policies.items()
        }
        for regime in REGIMES
    }


def run(kite, loon):
    result = []
    for policy, sample in zip(kite, loon, strict=True):
        if (
            policy["device"] != sample["device"]
            or policy["conditions"].keys() != sample["conditions"].keys()
        ):
            raise ValueError("Unmatched KITE and LOON conditions")
        conditions = {
            q: freeze(tables, sample["conditions"][q]["events"])
            for q, tables in policy["conditions"].items()
        }
        result.append(
            {
                "device": sample["device"],
                "seed": sample["seed"],
                "conditions": conditions,
            }
        )
    return result


if __name__ == "__main__":
    kite, loon = (
        json.loads(Path(path).read_text(encoding="utf-8")) for path in sys.argv[1:]
    )
    print(json.dumps(run(kite, loon), sort_keys=True, separators=(",", ":")))
