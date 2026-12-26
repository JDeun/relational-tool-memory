"""R5900. Freeze purchases and all forecasts before the shared-regime replay."""

import numpy as np
import rtm_priority_plan as first
import rtm_priority_sharing as state

io = state.io
DEST = first.base.data.prior.file(5900, "sharing-plan")


def prepare(p, env):
    if p.shape != (2, 5, 12, 4) or not ((p >= 0) & (p <= 1)).all():
        raise ValueError("Incomplete forecasts")
    power = ((2 * p - 1) ** 2).sum(-1)
    grid = env["grid"]
    mask = np.stack(
        [state.select(w, grid, cap) for w in power.reshape(-1, 12) for cap in range(4)]
    ).reshape(2, 5, 4, 4096, 12)
    count = mask.sum(-1)
    np.testing.assert_array_equal(
        count,
        np.broadcast_to(np.minimum(grid.sum(-1), np.arange(4)[:, None]), count.shape),
    )
    if (mask[:, :, :-1] & ~mask[:, :, 1:]).any():
        raise ValueError("Unstable tie break")
    # Branch codes refer to purchased tools in ascending tool order.
    request = np.stack([mask.any(axis=(0, 1, 2, 3)), np.zeros(12, bool)])
    r = env["risk"][:, :, None, None]
    other = r + (1 - 2 * r) * p[:, :, None, None, :, :]
    quiet = env["quiet"][0] + (1 - 2 * env["quiet"][0]) * p
    return {
        "p": p,
        "mask": mask,
        "request": request,
        "other": other,
        "quiet": quiet,
        "checked": np.stack([p, 1 - p], axis=2),
    }


def report():
    versions = first.base.locks.PINS
    e = io.load(state.DEST, versions[5899])
    initial = io.load(first.DEST, versions[5896])
    return {
        "run": 5900,
        "registration": state.REG,
        "source": versions[5896],
        "grid": versions[5899],
        "models": first.base.primary.MODELS,
        "arms": first.ARMS,
        "rules": state.RULES,
        "axes": "mask: model,reader,cap,pattern,tool. other: model,reader,reply branch,rule,tool,request. checked: model,reader,isolated reply,tool,request.",
    }, prepare(initial["p"], e)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    io.save(DEST, *report())
