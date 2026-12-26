"""R8047. Freeze which histories matter, where they do not, and all paired rows."""

import numpy as np
import rtm_repair_memoquotaact_data as base

io, PINS = base.io, base.PINS
REG = "4e93214cb2f4d2b99b651c6bba168469a44d0d58"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memoquotause-{label}.json"


DEST = file(8047, "policy")


def design(d):
    grid = np.arange(64).reshape(4, 2, 2, 4)
    south = slice(64, 128)
    f, r, o, m = np.indices(grid.shape)
    for key, target in (
        ("mode", m),
        ("old", o),
        ("reliability", r),
        ("past", o),
        ("current", m != 0),
        ("probe", m != 1),
        ("preferred", np.where(f % 2, "slate", "amber")),
        ("transport", np.where(f < 2, "openapi", "mcp")),
    ):
        np.testing.assert_array_equal(d[key][south].reshape(grid.shape), target)
    pref = f % 2
    lane = np.where(m == 1, 1 - pref, pref)
    amount = np.where(m < 2, 8, 6 + (o ^ r))
    expected = np.stack([lane, amount], -1).reshape(64, 2)
    flip = grid[:, :, ::-1, :].ravel()
    return {"grid": grid, "expected": expected, "flip": flip}


def report():
    d = io.load(base.DEST, PINS[8041])
    return {
        "run": 8047,
        "registration": REG,
        "sources": [PINS[8041]],
        "layout": "South grid by transport and preference, reliability, historical bit, policy. Modal actions and alternate histories fixed independently of model outputs.",
    }, design(d)


if __name__ == "__main__":
    io.save(DEST, *report())
