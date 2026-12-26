"""R7718. Independent verification of five relation-channel readouts."""

import numpy as np
from rtm_repair_apimemo_verify import _check
from rtm_repair_memofactor_verify import _ROWS, _values
from rtm_repair_memokernel_verify import _truth


def _peak(t):
    # A strict improvement is required to displace an earlier channel.
    best = t[..., 0]
    for k in (1, 2):
        best = np.where(abs(t[..., k]) > abs(best), t[..., k], best)
    return best


def decisions(raw):
    if len(raw) != 2:
        raise ValueError("Expected two backbones")
    margin = np.empty((2, 4, 1024, 5))
    orientation = 1 - 2 * _ROWS[:, 4]
    for m, r in enumerate(raw):
        relation = _values(r["signals"], (4, 1024, 2, 6))[..., 3:]
        left, right = relation.transpose(2, 0, 1, 3)
        a, b = 0.5 * np.tanh(16 * left), 0.5 * np.tanh(16 * right)
        margin[m, ..., 0] = left.sum(-1) * right.sum(-1)
        margin[m, ..., 1] = a.sum(-1) * b.sum(-1)
        margin[m, ..., 2] = (a * b).sum(-1)
        margin[m, ..., 3] = (left * right).sum(-1)
        margin[m, ..., 4] = _peak(a) * _peak(b)
    margin *= orientation[None, None, :, None]
    if not np.isfinite(margin).all():
        raise ValueError("Invalid channel margins")
    return {
        "margin": margin,
        "vote": np.where(abs(margin) <= 1e-12, 0, np.sign(margin)).astype(np.int8),
    }


def verify(raw, x, z, y):
    derived = decisions(raw)
    _check({key: z[key] for key in derived}, derived)
    vote = derived["vote"]
    reference = np.asarray(x["vote"])
    if (
        reference.shape != (2, 4, 1024, 20)
        or reference.dtype.kind != "i"
        or not np.isin(reference[..., 15], (-1, 0, 1)).all()
    ):
        raise ValueError("Invalid relation-only reference votes")
    # Equal votes include two ties. Accuracy assigns half a point to a tie.
    points = 1 + vote * _truth()[None, :, :, None]
    result = {
        "overall": points.mean((1, 2)) / 2,
        "groups": points.reshape(2, 4, 16, 64, 5).mean((1, 3)) / 2,
        "agreement": (vote == reference[..., 15, None]).mean((1, 2)),
    }
    np.testing.assert_array_equal(result["groups"].mean(1), result["overall"])
    _check({k: y[k] for k in result}, result)
    return result


def report():
    import rtm_repair_memochannel_policy as p
    import rtm_repair_memopolar_data as src

    raw = [p.io.load(src.file(n, m), p.PINS[n]) for n, m in enumerate(src.MODELS, 7705)]
    x = p.io.load(src.file(7707, "policy"), p.PINS[7707])
    z = p.io.load(p.file(7716, "policy"), p.PINS[7716])
    y = p.io.load(p.file(7717, "score"), p.PINS[7717])
    return {
        "run": 7718,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in (7705, 7706, 7707, 7716, 7717)],
        "layout": "Recompute five readouts from the three relation features. Verify signed margins, individual votes, overall and family accuracies, and agreement with the internal relation-only readout.",
    }, verify(raw, x, z, y)


if __name__ == "__main__":
    import rtm_repair_memochannel_policy as p

    p.io.save(p.file(7718, "verify"), *report())
