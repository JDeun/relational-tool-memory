"""R8034. Replay both prompts and check the change in generated quantities."""

import json

import numpy as np
import rtm_repair_memolane_env as env
import rtm_repair_memolane_verify as replay


def _amounts(d, suffix, valid):
    """Recover the number even for a valid request the provider refused."""
    result = np.full(valid.shape, -1, dtype=np.int64)
    for key in zip(*np.nonzero(valid), strict=True):
        _, i, task, _ = key
        transport = d["transport"].item(i)
        root, count, _ = env.FIELDS[transport]
        prefix = env.prefix(transport, d["site"].item(i))
        if task:
            prefix += env.suffix(transport, d["preferred"].item(i), 0).removesuffix(
                "0}}}"
            )
        result[key] = json.loads(prefix + suffix.item(key))[root][count]["value"]
    return result


def verify(d, old_y, old_z, y, z):
    """Compare paired continuations for the same cases under examples 1 and 2."""
    old = replay.verify(d, old_y, old_z)["checks"]
    result = replay.verify(d, y, z)
    new = result["checks"]
    before = _amounts(d, old_y["suffix"], old[..., 0])
    after = _amounts(d, y["suffix"], new[..., 0])
    copied = (before == 1) & (after == 2)
    result.update(
        amounts=np.stack((before, after), axis=-1),
        copied=copied,
        delta=np.count_nonzero(new[..., 2], axis=1)
        - np.count_nonzero(old[..., 2], axis=1),
        copyGate=np.count_nonzero(copied[..., 2], axis=1) >= 8,
    )
    for name in ("amounts", "copied", "delta", "copyGate"):
        expected = result[name]
        replay._require(z[name], expected.shape, expected.dtype.kind, name)
        np.testing.assert_array_equal(z[name], expected, err_msg=name)
    return result


def report(*, save=False):
    import rtm_repair_memolaneexample_data as p

    old_y = p.io.load(p.source.file(8026, "policy"), p.PINS[8026])
    old_z = p.io.load(p.source.file(8027, "score"), p.PINS[8027])
    d = p.io.load(p.DEST, p.PINS[8029])
    y = p.io.load(p.file(8032, "policy"), p.PINS[8032])
    z = p.io.load(p.file(8033, "score"), p.PINS[8033])
    result = verify(d, old_y, old_z, y, z)
    meta = {
        "run": 8034,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in (8026, 8027, 8029, 8032, 8033)],
        "layout": "Replay both prompts. Amounts by model, case, task, arm and old/new example include refusals and use -1 for invalid JSON. Check 1 to 2 transitions, exact count changes and the eight-case slot threshold.",
    }
    if save:
        p.io.save(p.file(8034, "verify"), meta, result)
    return meta, result


if __name__ == "__main__":
    report(save=True)
