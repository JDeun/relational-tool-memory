"""Open the held setting only after the caller verifies the remote seal."""

import hashlib
import json
import sys
from pathlib import Path


def dump(dest, data):
    with dest.open("x") as f:
        json.dump(
            data,
            f,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        f.write("\n")


def run(root, stage):
    if stage == "grade":
        from rtm_repair_memodaydory_slant_grade import grade

        def read(n):
            return json.loads((root / (n + ".json")).read_text())

        print(
            json.dumps(
                grade(read("history"), read("targets"), read("predictions")),
                sort_keys=True,
                indent=2,
                allow_nan=False,
            )
        )
        return
    from rtm_repair_memodaydory_slant_device import episode, indices, prompts, target

    if stage == "history":
        root.mkdir(exist_ok=False)
        dump(root / "prompts.json", prompts())
        dump(root / "history.json", [episode(*k) for k in indices()])
    elif stage == "targets" and not (root / "targets.json").exists():
        seal = dict(
            row.split()[::-1]
            for row in (root / "outputs.sha256").read_text().splitlines()
        )
        if (
            seal.keys() != {"trace.npz", "trace.json", "predictions.json"}
            or hashlib.sha256((root / "predictions.json").read_bytes()).hexdigest()
            != seal["predictions.json"]
        ):
            raise ValueError("Missing seal")
        dump(root / "targets.json", [target(*k) for k in indices()])
    else:
        raise ValueError("Unknown phase or duplicate targets")


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2])
