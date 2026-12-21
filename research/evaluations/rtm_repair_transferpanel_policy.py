"""R7003. Apply the frozen shared-axis decoder without any new fitting."""

import numpy as np
import rtm_repair_glass_policy as base
import rtm_repair_transferpanel_data as src

io, PINS, live = src.io, src.PINS, base.live
DEST = src.file(7003, "policy")


def predict(run, route, grid, weights):
    if weights.shape != (2, 2) or not np.isfinite(weights).all():
        raise ValueError("Invalid frozen weights")
    choice, role, bits = base.predict(run, route, grid)
    signal = np.sign(src.paired(run["sharedPlane"]) @ weights).astype(np.int8)
    idx = base.read.base.unpack(np.arange(1024)).astype(int)
    d = base.read.layer.rows(64)[idx, 0]
    votes, recovered = [], []
    for j, h in enumerate(grid):
        current = signal[idx ^ int(h < 0)]
        if h < 0:
            current[..., 1] *= -1
        score = base.old.judge(current, role[1, j], d, h)
        votes.append(base.read.vote(score))
        recovered.append(current)
    return (
        np.concatenate([choice, np.stack(votes)[None]]),
        np.concatenate([role, role[1:2]]),
        np.concatenate([bits, np.stack(recovered)[None]]),
    )


def report():
    grid = io.load(live.DEST, PINS[6985])["grid"]
    data = io.load(src.DEST, PINS[7000])
    results = []
    for j, name in enumerate(src.MODELS):
        run = io.load(src.file(7001 + j, name), PINS[7001 + j])
        w = data["weights"][j]
        results.append(
            (*predict(run, data["route"], grid, w), *base.replay(run, weights=w))
        )
    choice, role, bits, physical, tool, checks = (
        np.stack(x) for x in zip(*results, strict=True)
    )
    passed = (checks[:, :3].max(-1) <= 0.002) & (checks[:, 3:6].sum(-1) == 0)
    return {
        "run": 7003,
        "registration": src.REG,
        "sources": [PINS[n] for n in (6985, 7000, 7001, 7002)],
        "methods": src.METHODS,
        "layout": "R6991 controls followed by shared signs transformed using the frozen R7000 matrix. Physical replay and restoration checks use the new reader.",
    }, {
        "grid": grid,
        "choice": choice,
        "role": role,
        "bits": bits,
        "physicalChoice": physical,
        "physicalRole": tool,
        "checks": checks,
        "passed": passed,
    }


if __name__ == "__main__":
    io.save(DEST, *report())
