"""R8070. Rebuild the sensitivity grid in integer units, one southern case at a time."""

import numpy as np


def verify(d, y, z):
    south = np.flatnonzero(d["site"] == "south")
    if (
        len(south) != 64
        or y["pred"].shape != (2, 64, 10, 2)
        or y["direct"].shape != (64, 5, 2)
    ):
        raise ValueError("Expected 64 southern actions and two models")
    totals = np.zeros((9, 2, 6), dtype=int)
    mass = np.zeros(9, dtype=int)
    for row, i in enumerate(south):
        mode = int(d["mode"][i])
        if mode not in range(4):
            raise ValueError("Invalid southern policy")
        predicted_seven = bool(d["past"][i]) != bool(d["reliability"][i])
        matches = predicted_seven == (mode == 3)
        target = d["target"][i]
        right = np.empty((2, 6), dtype=bool)
        for column, arm in enumerate((0, 5, 7, 8, 9)):
            right[:, column] = (y["pred"][:, row, arm] == target).all(-1)
        right[:, 5] = np.array_equal(y["direct"][row, 0], target)
        # At r=k/8 each history has 16 units, divided as 4, 4, k and 8-k.
        for k in range(9):
            units = 4 if mode < 2 else (k if matches else 8 - k)
            totals[k] += right * units
            mass[k] += units
    np.testing.assert_array_equal(mass, np.full(9, 256))
    intercept = totals[0]
    slope = totals[8] - totals[0]
    for k in range(9):
        np.testing.assert_array_equal(8 * totals[k], 8 * intercept + k * slope)
    delta = totals[:, :, 0] - totals[:, :, 1]
    result = {
        "accuracy": totals / 256,
        "coeff": np.stack((intercept, slope), axis=-1) / 256,
        "delta": delta / 256,
        "pass": (100 * delta[7] >= 5 * 256) & (100 * delta[1] >= -2 * 256),
    }
    for key, expected in result.items():
        if z[key].shape != expected.shape or z[key].dtype.kind != expected.dtype.kind:
            raise ValueError(f"Unexpected {key} shape or dtype")
        np.testing.assert_array_equal(z[key], expected, err_msg=key)
    return result


def report(*, save=False):
    import rtm_repair_memoquotashift_policy as p

    d = p.io.load(p.base.DEST, p.PINS[8062])
    y = p.io.load(p.base.file(8065, "policy"), p.PINS[8065])
    z = p.io.load(p.file(8069, "score"), p.PINS[8069])
    result = verify(d, y, z)
    meta = {
        "run": 8070,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in (8062, 8065, 8068, 8069)],
        "layout": "Recount each southern action in 1/256 units at nine reliability levels. Verify slopes, intercepts, exact gains over removing history and both reliability thresholds.",
    }
    if save:
        p.io.save(p.file(8070, "verify"), meta, result)
    return meta, result


if __name__ == "__main__":
    report(save=True)
