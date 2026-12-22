"""R8067. Audit the public-evidence quantity batches, then replay paired gains."""

from collections import Counter

import numpy as np
import rtm_repair_memoquotapair_verify as paired


def _schedule(old_d, d):
    """Use only northern public records to identify all duplicate inputs."""
    task = np.tile([0, 1], 32)
    for data in (old_d, d):
        np.testing.assert_array_equal(data["task"], task)
        steps = data["steps"]
        if steps.shape != (64, 8) or steps.dtype.kind not in "iu":
            raise ValueError("Expected 64 training steps of eight integer row IDs")
        for start in range(0, 64, 16):
            for offset in (0, 1):
                epoch = steps[start + offset : start + 16 : 2]
                np.testing.assert_array_equal(np.sort(epoch.ravel()), np.arange(64))
    np.testing.assert_array_equal(old_d["steps"][::2], d["steps"][::2], strict=True)
    np.testing.assert_array_equal(d["site"][:64], np.full(64, "north"))
    fields = ("transport", "preferred", "past", "current", "probe", "reliability")
    keys = list(zip(*(d[name][:64] for name in fields), strict=True))
    frequency = Counter(keys)
    if Counter(frequency.values()) != {1: 32, 2: 16}:
        raise ValueError("Expected 16 duplicate pairs and 32 singletons")
    for batch in d["steps"][1::2]:
        local = Counter(keys[i] for i in batch)
        if any(count != frequency[key] for key, count in local.items()):
            raise ValueError("Split duplicate public inputs")
        if Counter(local.values()) != {1: 4, 2: 2}:
            raise ValueError(
                "Expected two pairs and four singletons per quantity batch"
            )


def verify(old_d, old_y, old_z, d, y, z):
    _schedule(old_d, d)
    # The previous replay enforces equality for every other data field. Keep
    # the saved arrays intact and compare the disabled and text controls.
    aligned = {**d, "steps": old_d["steps"]}
    return paired.verify(old_d, old_y, old_z, aligned, y, z)


def report(*, save=False):
    import rtm_repair_memoquotabatch_data as p

    old_d = p.io.load(p.base.DEST, p.PINS[8056])
    old_y = p.io.load(p.base.file(8059, "policy"), p.PINS[8059])
    old_z = p.io.load(p.base.file(8060, "score"), p.PINS[8060])
    d = p.io.load(p.DEST, p.PINS[8062])
    y = p.io.load(p.file(8065, "policy"), p.PINS[8065])
    z = p.io.load(p.file(8066, "score"), p.PINS[8066])
    result = verify(old_d, old_y, old_z, d, y, z)
    meta = {
        "run": 8067,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in (8056, 8059, 8060, 8062, 8065, 8066)],
        "layout": "Reconstruct duplicate northern inputs from public observations. Check complete epochs, fixed lane batches and two pairs plus four singletons per quantity batch. Replay paired gains against R8060.",
    }
    if save:
        p.io.save(p.file(8067, "verify"), meta, result)
    return meta, result


if __name__ == "__main__":
    report(save=True)
