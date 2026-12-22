"""R8048. Exact action changes across matched evidence, conditional on current probes."""

import numpy as np
import rtm_repair_memoquotause_policy as p

io, PINS = p.io, p.PINS
LOCK = "b0330e341f57ea7e8fb848f0e3c765d320fde5330ddabcb2f856ba334f67fffc"
COMMIT = "8fdf81ede2016a30248f03618c342ffd44b34405"
DEST = p.file(8048, "score")


def evaluate(x, y):
    table = np.broadcast_to(y["direct"][None, :, :1, :], (2, 64, 1, 2))
    actions = np.concatenate((y["pred"], table), axis=2).transpose(0, 2, 1, 3)
    g = actions[:, :, x["grid"]]
    ok = (actions == x["expected"]).all(-1)[:, :, x["grid"]]
    obvious = ok[..., :2].all((3, 4, 5))
    uncertain = ok[..., 2:].all((3, 4, 5))
    groups = np.stack((obvious, uncertain, obvious & uncertain), -1)
    counts = groups.sum(2)
    changes = np.stack(
        [
            (np.diff(g[..., :3, :], axis=axis) != 0).any(-1).sum((2, 3, 4))
            for axis in (4, 3)
        ],
        -1,
    )
    aliases = (g[..., 2, :] != g[..., 3, :]).any(-1).sum((2, 3, 4))
    flips = (actions[:, 7] != actions[:, 0, x["flip"]]).any(-1).sum(1)
    gate = (counts[:, 0, 2] >= 3) & (aliases == 0).all(1) & (flips == 0)
    return {
        "groups": groups,
        "counts": counts,
        "changes": changes,
        "aliases": aliases,
        "flips": flips,
        "pass": gate,
    }


def report():
    if PINS[8047] != LOCK:
        raise ValueError("Changed counterfactual design")
    x = io.load(p.DEST, LOCK)
    y = io.load(p.base.file(8044, "policy"), PINS[8044])
    return {
        "run": 8048,
        "registration": p.REG,
        "sources": [PINS[8044], LOCK],
        "commit": COMMIT,
        "freeze": LOCK,
        "arms": (*p.base.ARMS, "table"),
        "layout": "Group success on all unambiguous, all ambiguous, both. Changes by mode 0/1/2 and intervention history/reliability, eight unordered pairs each. Aliases and flips count inconsistencies.",
    }, evaluate(x, y)


if __name__ == "__main__":
    io.save(DEST, *report())
