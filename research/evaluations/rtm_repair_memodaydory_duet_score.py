"""Rebuild all count tables from archived forecasts without the GB10 bundle."""

import hashlib
import json
import sys
from pathlib import Path

from rtm_repair_memodaydory_duet_grade import grade


def public(src):
    names = {"predictions.json", "trace.json", "trace.npz"}
    digests = {
        name: digest
        for digest, name in (
            line.split() for line in (src / "outputs.sha256").read_text().splitlines()
        )
    }
    if (
        digests.keys() != names
        or hashlib.sha256((src / "predictions.json").read_bytes()).hexdigest()
        != digests["predictions.json"]
    ):
        raise ValueError("Wrong public forecast digest")

    def get(name):
        return json.loads((src / (name + ".json")).read_text())

    return grade(
        get("history")["validation"], get("targets"), get("predictions"), get("stats")
    )


if __name__ == "__main__":
    print(
        json.dumps(
            public(Path(sys.argv[1])),
            ensure_ascii=False,
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
    )
