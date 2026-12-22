"""R8061. Replay the changed write position against the paired encoder."""

import numpy as np
import rtm_repair_memoquotapair_verify as paired


def verify(old_d, old_y, old_z, d, y, z):
    # The paired replay already enforces identical direct, off and text actions.
    # Changing the write location must leave the external projection alone too.
    np.testing.assert_array_equal(
        old_y["pred"][:, :, 9], y["pred"][:, :, 9], err_msg="external"
    )
    return paired.verify(old_d, old_y, old_z, d, y, z)


def report(*, save=False):
    import rtm_repair_memoquotanear_data as p

    old_d = p.io.load(p.base.DEST, p.PINS[8050])
    old_y = p.io.load(p.base.file(8053, "policy"), p.PINS[8053])
    old_z = p.io.load(p.base.file(8054, "score"), p.PINS[8054])
    d = p.io.load(p.DEST, p.PINS[8056])
    y = p.io.load(p.file(8059, "policy"), p.PINS[8059])
    z = p.io.load(p.file(8060, "score"), p.PINS[8060])
    result = verify(old_d, old_y, old_z, d, y, z)
    meta = {
        "run": 8061,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in (8050, 8053, 8054, 8056, 8059, 8060)],
        "layout": "Check unchanged data and direct, off, text and external actions. Replay regional permissions, conditional history use and paired gains relative to the R8054 slot.",
    }
    if save:
        p.io.save(p.file(8061, "verify"), meta, result)
    return meta, result


if __name__ == "__main__":
    report(save=True)
