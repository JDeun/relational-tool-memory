"""R5879. Lock a single probe per group and both possible responses, without target outcomes."""

import numpy as np
import rtm_prefix_blend as blend
import rtm_prefix_locks as locks
import rtm_prefix_scope as scope

io = scope.io
GRID = "2655cc4ce8e54080add635c98432f4a39549030f7fd3e90161f7ad23d1bc6e65"
INPUT = locks.PINS.get(5876)
ARMS = blend.ARMS[:3]
DEST = scope.data.file(5879, "scope-plan")


def prepare(prob, env):
    if prob.shape != (2, 3, 2, 48):
        raise ValueError("Expected two backbones and three readers")
    np.testing.assert_array_equal(prob[:, :, 1], 1 - prob[:, :, 0])
    p = prob[:, :, 0].reshape(2, 3, 12, 4)
    rows = [scope.decide(p[i, j], env["rates"]) for i, j in np.ndindex(2, 3)]
    raw = {
        k: np.stack([v[k] for v in rows]).reshape(2, 3, *rows[0][k].shape)
        for k in rows[0]
    }
    raw["p"] = p
    # One reply is enough to identify this request's reversal. Other requests
    # never get the worker's true deployment class or actual reversal.
    addresses = raw["index"][:, :, None, None, None, :, None]
    mask = raw["buy"][..., None] & (addresses == np.arange(4))
    np.testing.assert_array_equal(mask.sum(-1), raw["buy"])
    unique, back = np.unique(mask.reshape(-1, 48), axis=0, return_inverse=True)
    raw["request"] = np.repeat(unique[:, None], 2, axis=1)
    raw["row"] = back.reshape(raw["buy"].shape[:-1])
    np.testing.assert_array_equal(
        unique[raw["row"]], mask.reshape(*raw["row"].shape, 48)
    )
    return raw


def report():
    v = io.load(blend.DEST, INPUT)
    primary = io.load(blend.plan.DEST, blend.LOCK)
    np.testing.assert_array_equal(primary["prob"][:, :2], v["prob"][:, :2])
    raw = prepare(v["prob"][:, :3], io.load(scope.DEST, GRID))
    return {
        "run": 5879,
        "registration": scope.REG,
        "grid": GRID,
        "source": INPUT,
        "models": blend.plan.MODELS,
        "arms": ARMS,
        "rules": scope.RULES,
        "axes": "buy = model,reader,true scope,policy,disagreements,tool. forecast appends response and item for canonical orientation. Reverse uses its complement. row selects the deduplicated request mask.",
    }, raw


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    io.save(DEST, *report())
