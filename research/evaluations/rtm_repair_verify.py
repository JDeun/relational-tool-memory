"""R6087. Independent replay of causal choices, costs, slopes, and memory geometry."""

import numpy as np
import rtm_identifier_verify as replay
import rtm_repair_check as check
import rtm_repair_score as score

data = score.data
PINS = score.PINS
io = score.io
plan = score.plan
actions = score.actions


def check_field_repair(pair, code, fix, probe):
    """Run a fresh two-call pipeline. Exactly one entry is replaced."""
    values = [op[2][0] for op in pair]
    cause = int(code) // 2
    example = 2 + int(code) % 2 + 2 * int(probe)
    values[cause] = pair[cause][2][example]
    values[fix] = pair[fix][2][0]
    for (_, fn, _), arg in zip(pair, values, strict=True):
        try:
            fn(arg)
        except data.EXCEPTIONS:
            return False
    return True


def inspect_history(pair, order, v, raw, k):
    for i, j in np.ndindex(2, 8):
        buy = v["buy"][i, j, k]
        for r, code in enumerate(order):
            if buy[r]:
                success = check_field_repair(pair, code, 0, True)
                if success != bool(raw["probe"][i, j, k] == ""):
                    raise ValueError("Probe receipt")
                fix = int(not success)
            else:
                fix = int(v["prob"][i, j, k, r] < 0.5)
            ok = check_field_repair(pair, code, fix, False)
            if fix != raw["fix"][i, j, k, r] or ok != raw["exact"][i, j, k, r]:
                raise ValueError("Outcome replay mismatch")


def check_reader(i, v):
    name = data.MODELS[i]
    x = io.load(data.file(6080 + i, name), PINS[6080 + i])
    raw = io.load(data.file(6082 + i, "fit-" + name), PINS[6082 + i])
    idx = x["reverse"][:288].reshape(24, 6, 2)
    points = x["mlpInput"][idx].astype(np.float64).mean(2)
    first = points[:, 0, None]
    other = points[:, 1, None]
    d0 = ((points[:, 2:] - first) ** 2).sum(-1)
    d1 = ((points[:, 2:] - other) ** 2).sum(-1)
    denom = ((first - other) ** 2).sum(-1)
    contrast = np.divide(
        d1 - d0, denom, out=np.zeros_like(d1), where=denom > 1e-12
    ).clip(-1, 1)
    np.testing.assert_allclose(raw["score"][5], contrast.ravel(), atol=1e-6, rtol=0)
    np.testing.assert_allclose(
        np.linalg.norm(raw["directions"], axis=1), 1.0, atol=1e-6
    )
    s = raw["score"]
    scale = np.sqrt(np.mean(s[:, :32] ** 2, -1))
    scale[scale < 1e-7] = 1.0
    t = v["slope"][i] * scale
    z = s[:, 32:48] / scale[:, None]
    labels = data.schedule()[8:12].ravel() < 2
    p = 1 / (1 + np.exp(-np.clip(z * t[:, None], -700, 700)))
    gradient = ((p - labels) * z).mean(1) + 1e-3 * t
    if np.min(gradient) < -1e-8 or np.max(abs(gradient * t)) > 1e-8:
        raise ValueError("Invalid fitted slope")
    np.testing.assert_array_equal(v["revision"][i, 0], v["revision"][i, 2])
    test = 1 / (1 + np.exp(-np.clip(s[:, 48:] * v["slope"][i, :, None], -700, 700)))
    np.testing.assert_allclose(test.reshape(8, 12, 4), v["prob"][i], rtol=0, atol=1e-12)
    return np.max(abs(contrast.ravel() - s[5]))


def main():
    for n, module in ((6079, data), (6084, plan), (6085, actions), (6086, score)):
        replay.compare(module.DEST, PINS[n], module.report()[1])
    v = io.load(plan.DEST, PINS[6084])
    raw = io.load(actions.DEST, PINS[6085])
    z = io.load(score.DEST, PINS[6086])
    for j, pair in enumerate(data.tools()[12:]):
        inspect_history(pair, data.schedule()[12 + j], v, raw, j)
    for key, value in check.verify(
        v["prob"], v["buy"], raw["exact"], z["target"], z["far"]
    ).items():
        np.testing.assert_array_equal(value, z[key])
    gap = max(check_reader(i, v) for i in range(2))
    print(
        "Projection gap",
        gap,
        "inspections",
        v["buy"].sum(),
        "repairs",
        raw["exact"].size,
        "unique",
        z["unique"],
    )


if __name__ == "__main__":
    main()
