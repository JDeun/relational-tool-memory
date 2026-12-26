"""R8085. Recount timing improvements for each seed, schedule and reader."""

import numpy as np
from rtm_repair_memoquotaaudit_verify import _records
from rtm_repair_memoquotanow_check import check


def _direct(public, choices):
    """Reconstruct the six immediate table actions using only the public bits."""
    transport, preferred, flag, past, current, probe = np.moveaxis(public, -1, 0)
    direction = np.take_along_axis(choices, transport[..., None], axis=2)
    # Only a failed preferred-six probe calls for the alternate lane.
    lane = preferred ^ (probe == 0)
    uncertain = (current == 1) & (probe == 1)
    prediction = np.where(past == flag, -1, 1)
    # Ignoring history leaves a tie, resolved to six.
    seven = direction * prediction[..., None] > 0
    quantity = np.where(uncertain[..., None], 6 + seven, 8)
    return np.stack(
        (np.broadcast_to(lane[..., None], quantity.shape), quantity), axis=-1
    )


def _actions(a, shape):
    if (
        a.shape != (*shape, 2)
        or a.dtype.kind not in "iu"
        or not np.isin(a[..., 0], (0, 1)).all()
        or not np.isin(a[..., 1], np.arange(1, 9)).all()
    ):
        raise ValueError("Expected a binary lane index and quantity from one to eight")
    return a


def _gates(accuracy, switched, direct):
    now = accuracy[..., 1]
    gain = now - accuracy[..., 0]
    recovery = switched[..., 1] - switched[..., 0]
    passed = (gain >= 0.01) & (recovery >= 0.05) & (now >= accuracy[..., 2])
    return {
        "gain": gain,
        "recovery": recovery,
        "pass": passed,
        "internal": now >= max(direct[4], direct[5]) + 0.02,
        "stable": passed.sum(axis=0) >= 2,
    }


def verify(x, z):
    _, changed, mode, preferred = _records(x, z)
    check(x["audit"], x["now_posterior"], x["now_shared"], x["now_choices"])
    actions = _actions(x["actions"], (3, 2, 2, *mode.shape, 4))
    off = _actions(x["off"], (2, *mode.shape))
    direct = _actions(x["direct"], (*mode.shape, 6))
    np.testing.assert_array_equal(direct, _direct(x["public"], x["now_choices"]))
    np.testing.assert_array_equal(
        actions[:, :, :, :, -1, :, 0],
        actions[:, :, :, :, -1, :, 1],
        err_msg="Last block has no new receipt",
    )
    if not changed.any():
        raise ValueError("No post-transition observations")
    # The alternate lane's best utility is five when the preferred lane
    # is capped. It wins only against the four-unit policy.
    target = np.stack((preferred ^ (mode == 1), np.array([8, 8, 6, 7])[mode]), axis=-1)
    exact = (actions == target[..., None, :]).all(-1)
    mask = np.zeros(mode.shape, bool)
    mask[:, 1:] = changed
    switched = exact[:, :, :, mask, :].mean(axis=3)
    accuracy = exact.mean(axis=(3, 4, 5))
    lookup = (direct == target[..., None, :]).all(-1).mean(axis=(0, 1, 2))
    result = {
        "accuracy": accuracy,
        "direct": lookup,
        "off": (off == target).all(-1).mean(axis=(1, 2, 3)),
        "switched": switched,
        **_gates(accuracy, switched, lookup),
    }
    for name, value in result.items():
        if z[name].shape != value.shape or z[name].dtype.kind != value.dtype.kind:
            raise ValueError(f"Unexpected {name} shape or dtype")
        if value.dtype.kind == "f":
            np.testing.assert_allclose(
                z[name], value, rtol=0, atol=1e-12, equal_nan=False, err_msg=name
            )
        else:
            np.testing.assert_array_equal(z[name], value, err_msg=name)
    return result


def report(*, save=False):
    import rtm_repair_memoquotapanel_policy as p
    import rtm_repair_memoquotaseed_data as source
    from rtm_repair_memoquotapanel_lookup import verify_actions

    d = p.io.load(source.DEST, p.PINS[8071])
    y = p.io.load(source.file(8074, "policy"), p.PINS[8074])
    x = p.io.load(p.DEST, p.PINS[8083])
    verify_actions(
        d, y, x["public"], x["choices"], x["now_choices"], x["actions"], x["off"]
    )
    z = p.io.load(p.file(8084, "score"), p.PINS[8084])
    result = verify(x, z)
    meta = {
        "run": 8085,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in (8071, 8074, 8083, 8084)],
        "layout": "Replay both audit timings, each frozen reader and direct choices. Recount exact requests and transport-specific transition gains before testing stability across three seeds.",
    }
    if save:
        p.io.save(p.file(8085, "verify"), meta, result)
    return meta, result


if __name__ == "__main__":
    report(save=True)
