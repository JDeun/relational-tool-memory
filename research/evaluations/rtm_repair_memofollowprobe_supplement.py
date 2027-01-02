"""Supplement to R8186 and R8189. These diagnostics never change the decisions."""

import json

import numpy as np
import rtm_repair_memofollowprobe_policy as p
from rtm_repair_memofollowblock_agreement import agreement, profile_identity
from rtm_repair_memofollowprobe_cross import cross
from rtm_repair_memofollowprobe_verify import differences


def recheck(actions, truth, group):
    """Independently index every sampled stream and family, with repetitions."""
    match = (actions == truth[None, ..., None, None]).sum((2, 3))
    cells = np.zeros((32, 16, 2, 2, 23), np.int64)
    np.add.at(cells, (np.arange(8192) // 256, group), match.transpose(1, 0, 2, 3))
    rng = np.random.default_rng(819006)
    stream = rng.integers(32, size=(4096, 32))
    wording = rng.integers(8, size=(4096, 2, 8))
    wording[:, 1] += 8
    samples = np.array(
        [cells[s].sum(0)[w].sum((0, 1)) for s, w in zip(stream, wording, strict=True)]
    )
    return np.percentile(differences(samples), [2.5, 97.5], axis=0).transpose(1, 2, 0)


def report():
    pins = p.PINS
    read = p.io.load
    d = read(p.source.DEST, pins[8182])
    fixed = read(p.source.file(8185, "policy"), pins[8185])
    check = read(p.DEST, pins[8188])
    z = read(p.file(8189, "score"), pins[8189])
    # Confirm the main audit has passed and the same predictions are used.
    verified = read(p.file(8190, "verify"), pins[8190])
    eq = np.testing.assert_array_equal
    eq(z["counts"], verified["counts"])
    y = check["prediction"]
    actions = np.stack((y[:, :, 0], y[:, np.arange(8192), z["nextState"]]), axis=2)
    eq((actions == z["truth"][None, ..., None, None]).sum((1, 2, 3)), z["counts"])
    families = d["group"][128:][check["index"]]
    interval = cross(actions, z["truth"], families)
    np.testing.assert_allclose(
        interval, recheck(actions, z["truth"], families), atol=1e-12, rtol=0
    )
    table = fixed["actions"]
    which = check["choice"][..., 0]
    return dict(
        profile=profile_identity(),
        cross=interval,
        changed=(which[..., 0] != which[..., 1]).sum(1),
        **agreement(table, d["target"], d["kind"][128:]),
    )


if __name__ == "__main__":
    print(
        json.dumps(
            {k: np.asarray(x).tolist() for k, x in report().items()},
            allow_nan=False,
            indent=2,
        )
    )
