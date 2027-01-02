"""One observation per (tool,input,setting). Never run held-out tools at import."""

import json
import sys
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaydory_orbit_text as first
import rtm_repair_memodaydory_orbit_values as second

REG = "fa6880088aa64729b650e3799233ca36781e91cd"
POOL = (*first.SPECS, *second.SPECS)


def draw():
    rng = np.random.default_rng(int(REG[:8], 16))
    return tuple(tuple(map(int, rng.permutation(6)[:2])) for _ in range(8))


DRAW = draw()
SPECS = tuple(
    {**spec, "inputs": tuple(spec["inputs"][j] for j in idx)}
    for spec, idx in zip(POOL, DRAW, strict=True)
)
SEED = 989101


def check():
    if any(len(set(s["inputs"])) != 6 or len(s["inputs"]) != 6 for s in POOL):
        raise ValueError("Expected six distinct candidates per pool")
    if len(SPECS) != 8 or len({s["name"] for s in SPECS}) != 8:
        raise ValueError("Eight tools required")
    for s in SPECS:
        if (
            set(s) != {"name", "settings", "inputs", "questions"}
            or len(s["settings"]) != 2
            or len(set(s["settings"])) != 2
            or len(s["inputs"]) != 2
            or len(set(s["inputs"])) != 2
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


def arrangement():
    rng = np.random.default_rng(SEED)
    return rng.integers(2, size=8), rng.permutation(32).reshape(8, 4)


def ids(held, pick=None):
    if not held:
        return [(t, 0, j) for t in range(8) for j in range(2)]
    if (
        not isinstance(pick, np.ndarray)
        or pick.dtype != np.int64
        or pick.shape != (8,)
        or not np.isin(pick, (0, 1)).all()
    ):
        raise ValueError("Need one sealed query per tool")
    actual = arrangement()[0] ^ pick
    return [(t, 1, int(actual[t]) ^ phase) for phase in (0, 1) for t in range(8)]


def load(path, seal, held, pick=None):
    check()
    if io.sha(path) != seal:
        raise ValueError("Unsealed observations")
    d = json.loads(path.read_text())
    if d["registration"] != REG or d["held"] is not held:
        raise ValueError("Wrong split")
    if d["draw"] != [list(row) for row in DRAW]:
        raise ValueError("Changed input pool selection")
    result = {}
    for key, row in zip(ids(held, pick), d["rows"], strict=True):
        verify(row, *key)
        result[key] = row
    return result


def capture(folder, prediction=None):
    check()
    held = prediction is not None
    pick = None
    if held:
        manifest = folder / "pass.json"
        if (
            io.sha(manifest) != prediction
            or io.sha(folder / "pass.npz") != json.loads(manifest.read_text())["raw"]
        ):
            raise ValueError("Expected committed predictions")
        pick = io.load(manifest, prediction)["pick"]
    elif (folder / "pass.json").exists():
        raise ValueError("History must predate inference")
    path = folder / ("targets.json" if held else "history.json")
    with path.open("x") as f:
        rows = []
        for t, i, j in ids(held, pick):
            engine = (first, second)[t // 4]
            value, p, q = engine.run(t % 4, DRAW[t][i], j)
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
                "draw": DRAW,
                "held": held,
                "python": sys.version.split()[0],
                "numpy": np.__version__,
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
