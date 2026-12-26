"""SHRIKE. Compare locked retrained controllers with and without a consistency constraint."""

import json
import sys
from pathlib import Path

import rtm_repair_memodaydory_quail as q

LEVELS = {"3/16", "7/16", "9/16", "13/16"}
MODES = {"fixed", "clear", "trained", "coherent", "product"}


def verify(item):
    if set(item["conditions"]) != LEVELS or set(item["audit"]) != LEVELS:
        raise ValueError("unregistered levels")
    for level, plans in item["conditions"].items():
        if set(plans) != MODES:
            raise ValueError("missing comparison")
        check = item["audit"][level]["coherent"]
        if check["negative"] or not check["tv"] <= 1e-12:
            raise ArithmeticError("inconsistent marginals")


def score(item):
    verify(item)
    return q.score(item)


if __name__ == "__main__":
    data = json.loads(Path(sys.argv[1]).read_text())
    print(json.dumps([score(d) for d in data], sort_keys=True))
