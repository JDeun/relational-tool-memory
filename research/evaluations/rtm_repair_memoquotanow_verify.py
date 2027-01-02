"""R8082. Recheck both receipt timings on identical streams and frozen actions."""

import numpy as np
import rtm_repair_memoquotaaudit_verify as delayed
from rtm_repair_memoquotaaudit_lookup import verify_actions
from rtm_repair_memoquotanow_check import check


def _compare(correct, recovery):
    # Subtract the matched request outcomes before averaging inside each stream.
    before, now = correct.astype(np.int8)
    candidate = now[..., 5, :]
    rivals = (before[..., 5, :], now[..., 2, :], now[..., 5, 2:3], now[..., 4, 2:3])
    differences = np.stack(
        [(candidate - rival).mean((1, 2)) for rival in rivals], axis=-1
    )
    n = len(differences)
    draws = np.random.default_rng(808002).integers(n, size=(4096, n))
    freq = np.zeros((4096, n), int)
    np.add.at(freq, (np.arange(4096)[:, None], draws), 1)
    means = np.einsum("bn,nrc->brc", freq, differences) / n
    interval = np.moveaxis(np.quantile(means, [0.025, 0.975], axis=0), 0, -1)
    delta = differences.mean(0)
    positive = interval[:2, :, 0] > 0
    return {
        "differences": differences,
        "delta": delta,
        "interval": interval,
        "recovery": recovery,
        "pass": (
            (delta[:2, 0] >= 0.01)
            & positive[:, 0]
            & (recovery[:2] >= 0.05)
            & (delta[:2, 1] >= 0)
        ),
        "internal": ((delta[:2, 2:] >= 0.02) & positive[:, 2:]).all(1),
    }


def verify(x, z):
    kind, changed, mode, preferred = delayed._records(x, z)
    check(x["audit"], x["now_posterior"], x["now_shared"], x["now_choices"])
    np.testing.assert_array_equal(
        x["actions"][:, -1],
        x["now_actions"][:, -1],
        err_msg="Unexpected final-block action change",
    )
    np.testing.assert_array_equal(
        x["actions"][..., :2, :, :],
        x["now_actions"][..., :2, :, :],
        err_msg="Fixed controllers changed with audit timing",
    )
    timings = [
        delayed._grade(x[name], mode, preferred) for name in ("actions", "now_actions")
    ]
    correct, approved = map(np.stack, zip(*timings, strict=True))
    choices = np.stack((x["choices"], x["now_choices"]))
    by_change = np.stack(
        [correct[:, :, 1:][:, changed == flag].mean(1) for flag in (False, True)],
        axis=1,
    )
    recovery = by_change[1, 1, 5] - by_change[0, 1, 5]
    result = {
        "correct": correct,
        "approved": approved,
        "accuracy": correct.mean((1, 2, 3)),
        "approval": approved.mean((1, 2, 3)),
        "byKind": np.stack(
            [correct[:, kind == k].mean((1, 2, 3)) for k in (0, 1)], axis=1
        ),
        "byChange": by_change,
        "usage": np.stack(
            [(choices == a).mean((1, 2, 3)) for a in (-1, 0, 1)], axis=-1
        ),
        **_compare(correct, recovery),
    }
    for key, expected in result.items():
        if z[key].shape != expected.shape or z[key].dtype.kind != expected.dtype.kind:
            raise ValueError(f"Unexpected {key} dimensions or dtype")
        if expected.dtype.kind == "f":
            np.testing.assert_allclose(
                z[key], expected, atol=1e-12, rtol=0, equal_nan=False, err_msg=key
            )
        else:
            np.testing.assert_array_equal(z[key], expected, err_msg=key)
    return result


def report(*, save=False):
    import rtm_repair_memoquotanow_policy as p

    d = p.io.load(p.base.DEST, p.PINS[8062])
    y = p.io.load(p.base.file(8065, "policy"), p.PINS[8065])
    x = p.io.load(p.DEST, p.PINS[8080])
    for timing in ("", "now_"):
        verify_actions(d, y, x["public"], x[timing + "choices"], x[timing + "actions"])
    z = p.io.load(p.file(8081, "score"), p.PINS[8081])
    result = verify(x, z)
    meta = {
        "run": 8082,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in (8062, 8065, 8080, 8081)],
        "layout": "Replay delayed and immediate evidence and verify both frozen action lookups. Check the final unaudited block, post-change recovery and paired stream percentile intervals.",
    }
    if save:
        p.io.save(p.file(8082, "verify"), meta, result)
    return meta, result


if __name__ == "__main__":
    report(save=True)
