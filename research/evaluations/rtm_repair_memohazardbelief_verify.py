"""R7770. Replay pre-check action mixtures in coordinates relative to truth."""

import numpy as np
from rtm_repair_apimemo_verify import _check

_LOW = (0.225, 0.175, 0.125, 0.075)
_HAZARD = (0.0, 0.01, 0.03, 0.06, 0.12)


def _round_even(num, den):
    whole, remainder = np.divmod(num, den)
    return whole + ((2 * remainder > den) | ((2 * remainder == den) & (whole % 2 == 1)))


def _kernel(method):
    # Condition on which request actually has the higher risk. Exchanging
    # the report polarity mirrors the belief grid or negates the score.
    # Four branches: high changed, high stayed, low changed, low stayed.
    if method == 0:
        k = np.arange(257)
        agree, oppose = k * 5 >= 4 * 256, k * 5 <= 256
        likelihood = np.array([4, 6, 1, 9])[:, None]
        support = likelihood * k
        total = support + likelihood[[2, 3, 0, 1]] * (256 - k)
        # In grid units the hazard-adjusted posterior is 8 + 240*support/total.
        dest = 8 + _round_even(240 * support, total)
    else:
        radius = 6 if method == 1 else 3 * 96
        k = np.arange(-radius, radius + 1)
        agree, oppose = k >= 3, k <= -3
        dest = radius + np.clip(k + np.array([3, -1, -3, 1])[:, None], -radius, radius)
    action = np.where(agree, 0, np.where(oppose, 2, 1))
    return action, dest


def _mix():
    mix = np.empty((4, 5, 3, 96, 3))
    for method in range(3):
        action, dest = _kernel(method)
        high = 1 - 0.5 * action
        for i, low in enumerate(_LOW):
            prob = np.array(
                [
                    high * (0.5 - low),
                    high * (0.5 + low),
                    (1 - high) * low,
                    (1 - high) * (1 - low),
                ]
            )
            for j, hazard in enumerate(_HAZARD):
                # Initial direction is uniform. Both orientations start
                # at the same neutral point in this relative frame.
                mass = np.zeros(len(action))
                mass[len(mass) // 2] = 1
                for t in range(96):
                    mix[i, j, method, t] = np.bincount(
                        action, weights=mass, minlength=3
                    )
                    updated = np.bincount(
                        dest.ravel(), weights=(prob * mass).ravel(), minlength=len(mass)
                    )
                    # The *real* hazard is applied after the observation.
                    # Only the internal update uses the assumed 1/32 hazard.
                    mass = (1 - hazard) * updated + hazard * updated[::-1]
    np.testing.assert_allclose(mix.sum(-1), 1.0, atol=1e-12, rtol=0)
    return mix


def _groups(riskgroups, mix):
    r = np.asarray(riskgroups)
    if (
        r.shape != (2, 5, 2, 16, 3, 5)
        or r.dtype.kind != "f"
        or not np.isfinite(r).all()
        or r.min() < 0
        or r.max() > 1
    ):
        raise ValueError("Invalid R7760 risk responses")
    # Only the margin and risk orders are invariant under interpolation.
    endpoints = r[..., 1:3]
    middle = (endpoints[:, 1:] + endpoints[:, :-1]) / 2
    margin = middle[..., 0].mean(0)
    high, low = middle[..., 1]
    arms = np.stack((high, margin, low), axis=-1)
    control = np.stack((margin, (high + low) / 2, high), axis=-1)
    groups = np.empty((4, 5, 2, 16, 3, 6))
    groups[..., :3] = np.einsum("ihpa,imfra->ihmfrp", mix.mean(3), arms)
    groups[..., 3:] = control[:, None]
    return groups


def verify(y, z, s):
    mix = _mix()
    _check({"mix": z["mix"]}, {"mix": mix})
    groups = _groups(y["riskgroups"], mix)
    _check({"groups": s["groups"]}, {"groups": groups})
    return {"mix": mix, "groups": groups}


def report(*, save=False):
    import rtm_repair_memoallocshift_policy as src
    import rtm_repair_memohazardbelief_policy as p

    sources = (7760, 7768, 7769)
    paths = (src.file(7760, "score"), p.file(7768, "policy"), p.file(7769, "score"))
    result = verify(
        *(p.io.load(path, p.PINS[n]) for path, n in zip(paths, sources, strict=True))
    )
    metadata = {
        "run": 7770,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in sources],
        "layout": "Reflect trust into the actual risk direction. Use integer posterior rounding, propagate selected responses before each possible reversal and independently recombine family scores.",
    }
    if save:
        p.io.save(p.file(7770, "verify"), metadata, result)
    return metadata, result


if __name__ == "__main__":
    report(save=True)
