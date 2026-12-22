"""R8044. Freeze constrained actions and audit training and inputs before scoring."""

import numpy as np
import rtm_repair_memoquotaact_data as p
import rtm_repair_memoquotaact_direct as direct

io, PINS = p.io, p.PINS
DEST = p.file(8044, "policy")
FIELDS = ("pred", "laneLogits", "amountLogits", "generalError", "restoreError")


def _array(x, name, shape, kinds):
    value = np.asarray(x[name])
    if (
        value.shape != shape
        or value.dtype.kind not in kinds
        or not np.isfinite(value).all()
    ):
        raise ValueError(f"Invalid shape, dtype or nonfinite values for {name}")
    return value


def _schedule(x, north, d):
    steps = _array(x, "steps", (64, 8), "iu")
    tasks = _array(x, "task", (64,), "iu")
    if not np.isin(tasks, (0, 1)).all():
        raise ValueError("Expected lane or amount task")
    if not np.array_equal(steps, d["steps"]) or not np.array_equal(tasks, d["task"]):
        raise ValueError("Training differs from the frozen R8041 schedule")
    # Each of the four 16-step cycles covers all north rows once for each
    # task, regardless of the order of the eight minibatches per task.
    for start in range(0, 64, 16):
        cycle = slice(start, start + 16)
        for task in (0, 1):
            seen = steps[cycle][tasks[cycle] == task]
            if not np.array_equal(np.sort(seen.ravel()), north):
                raise ValueError("Incomplete northern task cycle or held-out row")


def validate(x, d):
    north, south = (np.flatnonzero(d["site"] == s) for s in ("north", "south"))
    if d["site"].shape != (128,) or len(north) != 64 or len(south) != 64:
        raise ValueError("Expected two 64-case sites")
    _schedule(x, north, d)
    _array(x, "loss", (2, 64), "f")
    keys = _array(x, "keys", (64, 5), "if")
    bits = np.column_stack(
        [d[k][south] for k in ("past", "current", "probe", "reliability")]
        + [d["preferred"][south] == "slate"]
    )
    if not np.isin(bits, (0, 1)).all() or not np.array_equal(
        keys, 2 * bits.astype(int) - 1
    ):
        raise ValueError("Expected signed public inputs in south case order")
    pred = _array(x, "pred", (64, 10, 2), "iu")
    lane = _array(x, "laneLogits", (64, 10, 2), "f")
    amount = _array(x, "amountLogits", (64, 10, 8), "f")
    expected = np.stack((lane.argmax(-1), amount.argmax(-1) + 1), axis=-1)
    if not np.array_equal(pred, expected):
        raise ValueError("Actions differ from the constrained argmax")
    general = _array(x, "generalError", (), "fiu")
    restore = _array(x, "restoreError", (), "fiu")
    if not 0 <= general <= 0.003 or restore < 0:
        raise ValueError("Invalid error or failed disabled-write control")
    # Restore discrepancies must survive into scoring, including failed runs.
    return {name: np.asarray(x[name]) for name in FIELDS}


def report():
    d = io.load(p.DEST, PINS[8041])
    rows = [
        validate(io.load(p.file(n, name), PINS[n]), d)
        for n, name in enumerate(p.MODELS, 8042)
    ]
    z = {name: np.stack([row[name] for row in rows]) for name in FIELDS}
    z["direct"] = direct.predict(d)
    return {
        "run": 8044,
        "registration": p.REG,
        "sources": [PINS[n] for n in (8041, 8042, 8043)],
        "arms": p.ARMS,
        "directKeys": direct.KEYS,
        "layout": "Model, south case, arm and lane/amount. Direct predictions use five northern tables in directKeys order. Restore error is recorded without filtering predictions.",
    }, z


if __name__ == "__main__":
    io.save(DEST, *report())
