"""R8027. Execute generated continuations and separate signal from task success."""

import numpy as np
import rtm_repair_memolane_cases as cases
import rtm_repair_memolane_data as p
import rtm_repair_memolane_env as env

io, PINS = p.io, p.PINS
LOCK = "cff0180158f8bce2b0ca353c86748b25f34d9b09f4740f42be52c52637c78930"
COMMIT = "ea02dfb0f2c3ea915757cc49488179258ab23c16"
DEST = p.file(8027, "score")


def _gates(exact, contrast, restore):
    # Only the forced-lane task tests whether the slot still influences the
    # first generated token when both requests start with the same lane.
    paths = (contrast[:, :, 1, 2] > 0.001).sum(1)
    restored = restore.max((1, 2))
    paired = (exact[:, ::2, 1] & exact[:, 1::2, 1]).sum(1)
    blank, text, slot = np.moveaxis(exact.sum(1), 2, 0)
    path = paths >= 12
    passed = (
        path
        & (restored <= 0.003)
        & (paired[:, 2] >= 8)
        & (slot >= blank + 4).all(1)
        & (slot >= text - 1).all(1)
    )
    return {
        "paths": paths,
        "path": path,
        "paired": paired,
        "restored": restored,
        "pass": passed,
    }


def _execute(transport, site, now, start, continuation, ideal):
    valid, approved, lane, amount = env.execute(
        transport, site, now, start, continuation
    )
    accepted = valid and approved
    return valid, accepted, accepted and (lane, amount) == ideal


def score(d, y):
    suffix = y["suffix"]
    if suffix.shape != (2, 32, 2, 3) or suffix.dtype.kind != "U":
        raise ValueError("Expected model, case, task and arm continuations")
    for key, shape in (("contrast", (2, 16, 2, 3)), ("restore", (2, 32, 2))):
        values = y[key]
        if (
            values.shape != shape
            or values.dtype.kind not in "fiu"
            or not np.isfinite(values).all()
            or (values < 0).any()
        ):
            raise ValueError(f"Invalid maximum logit differences in {key}")
    for key in ("left", "right", "old"):
        np.testing.assert_array_equal(d[key][::2], d[key][1::2])
    for key in ("fresh", "now"):
        np.testing.assert_array_equal(d[key][::2], ~d[key][1::2])
    np.testing.assert_array_equal(suffix[:, ::2, :, 0], suffix[:, 1::2, :, 0])
    checks = np.empty((*suffix.shape, 3), bool)
    direct = np.empty((32, 2, 3), bool)
    for i in range(32):
        transport, site, now = (d[k][i].item() for k in ("transport", "site", "now"))
        start = env.prefix(transport, site)
        args = [
            d[k][i].item() for k in ("preferred", "other", "cap", "request", "fresh")
        ]
        for task in (0, 1):
            ideal = cases.decide(*args, task)
            reference = env.suffix(transport, *ideal)
            direct[i, task] = _execute(transport, site, now, start, reference, ideal)
            fixed = p.forced(transport, args[0]) if task else ""
            for model, arm in np.ndindex(2, 3):
                text = fixed + suffix[model, i, task, arm].item()
                checks[model, i, task, arm] = _execute(
                    transport, site, now, start, text, ideal
                )
    stable = d["old"] == d["now"]
    return {
        "checks": checks,
        "direct": direct,
        "summary": checks.mean(1),
        "stable": checks[:, stable].mean(1),
        "changed": checks[:, ~stable].mean(1),
        **_gates(checks[..., 2], y["contrast"], y["restore"]),
    }


def report():
    if PINS[8026] != LOCK:
        raise ValueError("Generated continuations changed")
    d = io.load(p.DEST, PINS[8023])
    y = io.load(p.file(8026, "policy"), LOCK)
    return {
        "run": 8027,
        "registration": p.REG,
        "sources": [PINS[8023], LOCK],
        "commit": COMMIT,
        "freeze": LOCK,
        "layout": "Model, case, task, blank/text/slot, valid/approved/approved exact. Direct retains case, task and metric. Stable and changed average their cases separately. Paths count forced-lane logit contrasts above 0.001. Paired counts both forced amounts correct. Both models must pass.",
    }, score(d, y)


if __name__ == "__main__":
    io.save(DEST, *report())
