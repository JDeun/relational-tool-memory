"""HAZEL. A controller sees three original responses and only requested checks."""

import json
import sys
from pathlib import Path


def route(schedule, abc, request):
    if len(abc) != 3 or not set(abc) <= {-1, 1}:
        raise ValueError("invalid reports")
    index = sum((v > 0) << i for i, v in enumerate(reversed(abc)))
    tree = schedule[index]
    if len(tree) != 7:
        raise ValueError("bad policy")
    j = 0
    seen = set()
    trace = ""
    for _ in range(3):
        letter = tree[j]
        if letter in "0123":
            return trace + letter
        if letter not in "4567" or len(seen) == 2:
            raise ValueError("missing stop")
        port = int(letter) - 4
        if port in seen:
            raise ValueError("repeated confirmation")
        seen.add(port)
        sign = request(port)
        if sign not in (-1, 1):
            raise ValueError("invalid channel")
        trace += str(port) + ("+" if sign == 1 else "-")
        j = 2 * j + 1 + (sign > 0)
    raise ValueError("missing answer")


def run_event(policy, row):
    return route(policy, row[3:6], lambda port: row[6 + port])


def predict(program, trial):
    if (program["device"], program["port"]) != (trial["device"], trial["port"]):
        raise ValueError("mismatched device")
    output = []
    for block in trial["blocks"]:
        positive = sum(row[6 + program["port"]] > 0 for row in block["calibration"])
        predictions = {
            name: [run_event(policy[positive], row) for row in block["test"]]
            for name, policy in program["policies"].items()
        }
        output.append({"positive": positive, "predictions": predictions})
    return {"device": trial["device"], "blocks": output}


if __name__ == "__main__":
    plans, tests = (json.loads(Path(s).read_text()) for s in sys.argv[1:])
    print(
        json.dumps(
            [predict(a, b) for a, b in zip(plans, tests, strict=True)], sort_keys=True
        )
    )
