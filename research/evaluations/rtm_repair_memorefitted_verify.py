"""R7745. Independent two-panel fitting and held-out single-display scores."""

import numpy as np
from rtm_repair_apimemo_verify import _check
from rtm_repair_memocontext_verify import _pool
from rtm_repair_memofactor_verify import _ROWS, _WORLDS, _values
from rtm_repair_memokernel_verify import _choices, _ridge, _truth

_ANSWER = 1 - 2 * _ROWS[:, 4]


def _evidence(d, raw):
    if len(raw) != 2:
        raise ValueError("Missing weighted features for a backbone")
    if "rows" in d:
        np.testing.assert_array_equal(d["rows"], _ROWS)
    if "worlds" in d:
        np.testing.assert_array_equal(d["worlds"], _WORLDS)
    width = d["testPhi"].shape[-1]
    bounds = (0, int(d["baseWidth"]), d["oldPhi"].shape[-1], width)
    if not 0 < bounds[1] < bounds[2] < width:
        raise ValueError("Incomplete feature blocks")
    phi = _values(d["testPhi"], (64, 2, 2, 2, width))
    change = phi[:, :, 1, 0] - phi[:, :, 1, 1]
    # Use the original float64 feature bank, not the two readers' rounded
    # copies of the unweighted channels.
    plain = _pool(phi[:, :, 0] * change[:, :, None], np.ones((1, width)), bounds)
    weighted = [_values(r["signals"], (4, 1024, 2, 6))[..., 3:] for r in raw]
    return np.stack([plain, *weighted])


def _fit(first, second):
    t = 0.5 * np.tanh(16 * np.concatenate((first, second), axis=0))
    # Only the joint regression sees the final A/B ordering. The side fit
    # uses one common vector and both option labels for each display.
    signed = t[:, :, 1] * _ANSWER[None, :, None]
    joint = (t[:, :, 0, :, None] * signed[:, :, None, :]).reshape(-1, 9)
    label = np.tile(_truth(), (2, 1))
    side = 1 - 2 * (_WORLDS[:, None, :] ^ _ROWS[None, :, 2:4])
    individual = np.tile(side, (2, 1, 1))
    return (
        _ridge(joint, label.reshape(-1, 1)).reshape(3, 3),
        _ridge(t.reshape(-1, 3), individual.reshape(-1, 1)).ravel(),
    )


def _predict(e, w, b):
    t = 0.5 * np.tanh(16 * e)
    joint = ((t[:, :, 0] @ w) * t[:, :, 1]).sum(-1)
    separate = (t @ b).prod(-1)
    raw = e.sum(-1).prod(-1)
    return np.stack((joint, separate, raw), -1) * _ANSWER[None, :, None]


def verify(data, records, z, y):
    if len(data) != 3 or len(records) != 3:
        raise ValueError("Expected two training panels and one held-out panel")
    first, second, test = (_evidence(d, r) for d, r in zip(data, records, strict=True))
    joint = _values(z["joint"], (3, 3, 3))
    side = _values(z["side"], (3, 3))
    saved = _values(z["margins"], (3, 4, 1024, 3))
    vote = np.empty(saved.shape, np.int8)
    for k in range(3):
        w, b = _fit(first[k], second[k])
        np.testing.assert_allclose(joint[k], w, atol=1e-8, rtol=0)
        np.testing.assert_allclose(side[k], b, atol=1e-8, rtol=0)
        predicted = _predict(test[k], w, b)
        vote[k] = _choices(predicted, saved[k])
    _check({"vote": z["vote"]}, {"vote": vote})
    points = 1 + vote * _truth()[None, :, :, None]
    result = {
        "overall": points.mean((1, 2)) / 2,
        "groups": points.reshape(3, 4, 16, 64, 3).mean((1, 3)) / 2,
    }
    np.testing.assert_array_equal(result["groups"].mean(1), result["overall"])
    _check({k: y[k] for k in result}, result)
    return result


def report():
    import rtm_repair_memocontext_data as src
    import rtm_repair_memorefitted_policy as p

    data, records = [], []
    for panel, n in ((src.previous.previous, 7704), (src.previous, 7719), (src, 7737)):
        data.append(p.io.load(panel.DEST, p.PINS[n]))
        records.append(
            [
                p.io.load(panel.file(j, m), p.PINS[j])
                for j, m in enumerate(panel.MODELS, n + 1)
            ]
        )
    z = p.io.load(p.file(7743, "policy"), p.PINS[7743])
    y = p.io.load(p.file(7744, "score"), p.PINS[7744])
    return {
        "run": 7745,
        "registration": p.REG,
        "sources": [
            p.PINS[n]
            for n in (7704, 7705, 7706, 7719, 7720, 7721, 7737, 7738, 7739, 7743, 7744)
        ],
        "layout": "Recompute unweighted features in float64 and independently fit one joint and one shared side regression for each evidence source. Verify all third-panel margins, votes and family accuracies.",
    }, verify(data, records, z, y)


if __name__ == "__main__":
    import rtm_repair_memorefitted_policy as p

    p.io.save(p.file(7745, "verify"), *report())
