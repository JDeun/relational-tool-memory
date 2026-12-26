"""One observation per (tool,input,setting). Never run held-out tools at import."""

import json
import sys
from pathlib import Path

import rtm_regex_alert as io
import rtm_repair_memodaydory_probe_io as first
import rtm_repair_memodaydory_probe_values as second

REG = "d310eacf6238507ed28fb2ce2a7ff3dd20a7db61"
SPECS = (*first.SPECS, *second.SPECS)
SEED = 987101


def check():
    if len(SPECS) != 8 or len({s["name"] for s in SPECS}) != 8:
        raise ValueError("Eight tools required")
    for s in SPECS:
        if (
            set(s) != {"name", "settings", "inputs", "questions"}
            or len(s["settings"]) != 2
            or len(set(s["settings"])) != 2
            or len(s["inputs"]) != 3
            or len(set(s["inputs"])) != 3
            or len(s["questions"]) != 2
            or any(len(q) != 2 for q in s["questions"])
        ):
            raise ValueError("Changed intervention")
        if any(
            not t or not t.isascii() or not t.isprintable()
            for t in (s["name"], *s["settings"], *s["inputs"])
        ):
            raise ValueError("Need printable ASCII call descriptions")


def verify(row, tool, sample, setting):
    if (
        row["id"] != [tool, sample, setting]
        or row["tool"] != SPECS[tool]["name"]
        or row["input"] != SPECS[tool]["inputs"][sample]
        or row["option"] != SPECS[tool]["settings"][setting]
    ):
        raise ValueError("Record lineage changed")
    if not (
        isinstance(row["output"], str)
        and row["output"]
        and row["output"].isprintable()
        and row["output"].isascii()
    ):
        raise ValueError("Unexpected output")
    if (
        len(row["bits"]) != 2
        or any(type(x) is not bool for x in row["bits"])
        or (not row["bits"][0] and row["bits"][1])
    ):
        raise ValueError("Invalid property outcome")


def ids(held):
    return [
        (t, i, j)
        for t in range(8)
        for i in ((2,) if held else (0, 1))
        for j in range(2)
    ]


def load(path, seal, held):
    check()
    if io.sha(path) != seal:
        raise ValueError("Unsealed observations")
    d = json.loads(path.read_text())
    if d["registration"] != REG or d["held"] is not held:
        raise ValueError("Wrong split")
    result = {}
    for key, row in zip(ids(held), d["rows"], strict=True):
        verify(row, *key)
        result[key] = row
    return result


def capture(folder, prediction=None):
    check()
    held = prediction is not None
    if held:
        manifest = folder / "pass.json"
        if (
            io.sha(manifest) != prediction
            or io.sha(folder / "pass.npz") != json.loads(manifest.read_text())["raw"]
        ):
            raise ValueError("Expected committed predictions")
    elif (folder / "pass.json").exists():
        raise ValueError("History must predate inference")
    path = folder / ("targets.json" if held else "history.json")
    with path.open("x") as f:
        rows = []
        for t, i, j in ids(held):
            engine = (first, second)[t // 4]
            value, p, q = engine.run(t % 4, i, j)
            s = SPECS[t]
            row = {
                "id": [t, i, j],
                "tool": s["name"],
                "input": s["inputs"][i],
                "option": s["settings"][j],
                "output": value,
                "bits": [p, q],
            }
            verify(row, t, i, j)
            rows.append(row)
        json.dump(
            {
                "registration": REG,
                "held": held,
                "python": sys.version.split()[0],
                "predictions": prediction,
                "rows": rows,
            },
            f,
            sort_keys=True,
            allow_nan=False,
            indent=2,
        )
        f.write("\n")
    print(path.name, io.sha(path), len(rows))


if __name__ == "__main__":
    mode, folder, *digest = sys.argv[1:]
    if (mode, len(digest)) not in (("history", 0), ("targets", 1)):
        raise ValueError("Expected history or targets with a prediction commitment")
    capture(Path(folder), *digest)
