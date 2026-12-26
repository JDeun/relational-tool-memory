"""R7799. Value of a corrective check when alternative records can flip an answer."""

import numpy as np
import rtm_repair_memointentvalue_policy as p
from rtm_repair_memodisplay_score import target
from rtm_repair_memofixedref_score import labels
from rtm_repair_memoretrust_score import adjusted

io, PINS = p.io, p.PINS
LOCK = "0b0035bfc688db02e90030ac230209ea0a2bb23e57de13119a8759cb82a49380"
COMMIT = "5cacd3e965802f73dbe901aaaeb7c3ac71632a5d"
DEST = p.file(7799, "score")


def effects(ref, d, m, z):
    side = (
        (d["vote"][..., [0, 4]] * labels()[None, ..., None])
        .mean(1)
        .reshape(2, 64, 2, 8, 2, 2)
    )
    joint = (
        (ref["vote"][..., [0, 18]] * target()[None, ..., None])
        .mean(1)
        .reshape(2, 64, 2, 8, 2)
    )
    a, b = (side[..., i, :][..., None, None, :] for i in (0, 1))
    c = joint[..., None, None, :]
    order = z["order"]
    if (
        order.shape != (2, 64, 2, 2, 2, 8, 3, 3, 2)
        or not np.isin(order, (-1, 0, 1)).all()
    ):
        raise ValueError("Invalid check plan")
    verify_left = (1 + order) / 2
    route = m["vote"][..., :3] * np.array([1, -1])[:, None]
    left = route[:, :, :, :, None, None, :, None, None]
    right = route[:, p.old.NEXT, :, None, :, None, :, None, None]
    both = verify_left.mean((3, 4))
    unverified_left = ((1 - verify_left) * left).mean((3, 4))
    unverified_right = (verify_left * right).mean((3, 4))
    rows = []
    for attenuation in (1, 0.5, 0):
        l = both + attenuation * unverified_left
        r = 1 - both + attenuation * unverified_right
        prod = attenuation * (unverified_left + unverified_right)
        # Exactly one corrected side: at least one version is right.
        values = np.stack(
            [
                0.5 + (l + r) / 4,
                0.5 + 0.5 * prod,
                0.5 + (l * a + r * b) / 4,
                0.5 + 0.5 * prod * c,
            ],
            -1,
        )
        rows.append(values.reshape(2, 16, 4, 2, 8, 3, 3, 2, 4).mean((2, 3, 4)))
    return np.stack(rows, axis=2)


def evaluate(ref, d, m, z, previous):
    groups = effects(ref, d, m, z)
    np.testing.assert_array_equal(
        groups[:, :, :, :, 0], previous["groups"][:, :, :, :3, 2]
    )
    np.testing.assert_array_equal(groups[:, :, 2, :, :, :, 0], 0.75)
    diff = groups[:, :, 1, 0, 2, 0] - groups[:, :, 1, 0, 0, 0]
    contrast = groups[:, :, 1, :1, 2, 0, 2:] - groups[:, :, 1, 1:3, 2, 1, 2:]
    gain = diff.mean(1)
    a = adjusted(diff[..., 2:3])[:, 0]
    b = adjusted(contrast.reshape(2, 16, 4)).reshape(2, 2, 2)
    keep = (
        (a <= 0.05)
        & (gain[:, 2] >= 0.01)
        & (gain[:, 0] >= -0.01)
        & (gain[:, 3] >= -0.01)
    )
    superior = keep & (b <= 0.05).all((1, 2)) & (contrast.mean(1) >= 0.01).all((1, 2))
    return {
        "groups": groups,
        "overall": groups.mean(1),
        "gain": gain,
        "adjusted": a,
        "againstDirect": b,
        "keep": keep,
        "superior": superior,
    }


def report():
    if PINS[7798] != LOCK:
        raise ValueError("Changed action rules")
    paths = [
        p.old.base.file(7774, "policy"),
        p.anchor.file(7780, "policy"),
        p.old.mix.DEST,
        p.DEST,
        p.old.file(7796, "score"),
    ]
    keys = [7774, 7780, 7792, 7798, 7796]
    return {
        "run": 7799,
        "registration": p.REG,
        "sources": [PINS[k] for k in keys],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Model, family, risk, router, check rule (low, change, change then low), reader, metric (version, both versions, individual answer, joint answer). First rule matches R7796 low-margin exactly.",
    }, evaluate(*(io.load(f, PINS[k]) for f, k in zip(paths, keys, strict=True)))


if __name__ == "__main__":
    io.save(DEST, *report())
