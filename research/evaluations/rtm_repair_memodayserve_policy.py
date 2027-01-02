"""R8767. Reconstruct timed locker choices and verify matched work before scoring."""

import numpy as np
import rtm_repair_memodayserve_data as data

_PANEL = (2, 6, 64)


def _array(value, name, shape, kinds):
    x = np.asarray(value)
    if x.shape != shape or x.dtype.kind not in kinds or not np.isfinite(x).all():
        raise ValueError(f"Invalid {name}")
    return x


def decode(scores, future, choice):
    """Use the source index directly only for the structural CPU baseline."""
    scores = _array(scores, "scores", (*_PANEL, 4, 2, 8), "f")
    future = _array(future, "future", (64, 4, 2), "iu")
    choice = _array(choice, "choice", (64,), "iu")
    if np.any((future < 0) | (future > 7)) or np.any(future[..., 0] == future[..., 1]):
        raise ValueError("Expected two distinct locker numbers in [0, 7]")
    if np.any((choice < 0) | (choice > 1)):
        raise ValueError("Invalid source index")
    if np.any(scores[:, 0]) or np.any(scores[:, 1:4, :, :, 1]):
        raise ValueError("Nonzero scores on unused branches")

    pred = np.empty((*_PANEL, 4), dtype=np.int64)
    pred[:, 0] = np.where(choice[:, None] == 0, future[..., 0], future[..., 1])

    # Singles already ran with the selected source (or with no source).
    # For the pairs, subtract the other branch in float64 before decoding.
    values = scores[:, 1:, :, :, 0].astype(np.float64)
    values[:, 3:] -= scores[:, 4:, :, :, 1].astype(np.float64)
    values[:, 3:] *= np.where(choice == 0, 1.0, -1.0)[:, None, None]
    # A membership mask removes source order; argmax retains the lower tie.
    allowed = (np.arange(8) == future[..., None]).any(axis=-2)
    pred[:, 1:] = np.where(allowed, values, -np.inf).argmax(-1)
    return pred


def validate(raw, future, choice):
    """Audit one backbone. Preserve genuine changes between arrival modes."""
    pred = decode(raw["scores"], future, choice)
    recorded = _array(raw["pred"], "pred", pred.shape, "i")
    np.testing.assert_array_equal(recorded, pred, strict=True, err_msg="timed choice")
    for key in ("cacheBytes", "tokens"):
        values = _array(raw[key], key, _PANEL, "iu")
        single = values[0, 1]
        if np.any(single <= 0):
            raise ValueError(f"Missing {key}")
        expected = np.array([0, 1, 1, 1, 2, 2])[:, None] * single
        np.testing.assert_array_equal(
            values, np.broadcast_to(expected, _PANEL), err_msg=key
        )
    peak = _array(raw["peakExtra"], "peakExtra", _PANEL, "iu")
    if np.any(peak < 0) or np.any(peak[:, 0]):
        raise ValueError("Invalid extra GPU allocation")
    if "forwards" in raw:
        calls = _array(raw["forwards"], "forwards", _PANEL, "iu")
        expected = np.zeros(_PANEL, dtype=np.int64)
        expected[0, 1:] = 5
        expected[1, 1:] = 2
        np.testing.assert_array_equal(calls, expected, err_msg="forwards")
    if "storageBytes" in raw:
        storage = _array(raw["storageBytes"], "storageBytes", _PANEL, "iu")
        if np.any(storage[:, 0]) or np.any(storage[:, 1:] <= 0):
            raise ValueError("Invalid physical cache storage")
    if "baseBytes" in raw or "reserved" in raw:
        base = _array(raw["baseBytes"], "baseBytes", _PANEL, "iu")
        reserved = _array(raw["reserved"], "reserved", _PANEL, "iu")
        if (
            np.any(base[:, 0])
            or np.any(reserved[:, 0])
            or np.any(base < 0)
            or np.any(base + peak > reserved)
        ):
            raise ValueError("Invalid allocator measurements")
    wall = _array(raw["wallMs"], "wallMs", _PANEL, "f")
    cpu = _array(raw["cpuMs"], "cpuMs", _PANEL, "f")
    done = _array(raw["completedMs"], "completedMs", (*_PANEL, 4), "f")
    if (
        np.any(wall <= 0)
        or np.any(cpu < 0)
        or np.any(done <= 0)
        or np.any(np.diff(done[0], axis=-1) < 0)
    ):
        raise ValueError("Invalid response times")
    np.testing.assert_allclose(done[..., -1], wall, rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(
        done[1], np.broadcast_to(wall[1, ..., None], done[1].shape)
    )

    meter = _array(raw["mJ"], "mJ", (2, 6, 8, 2), "if")
    if np.any(meter[:, 0] != -1) or np.any((meter < 0) & (meter != -1)):
        raise ValueError("Invalid device energy counter")
    start, end = meter[..., 0], meter[..., 1]
    return {
        "pred": pred,
        "matches": (pred[0] == pred[1]).sum(axis=(1, 2)),
        "energyAvailable": (start >= 0) & (end > start),
    }


def report():
    public, memory = data.read(8763), data.read(8764)
    np.testing.assert_array_equal(public["choice"], memory["choice"], strict=True)
    rows = []
    for n in (8765, 8766):
        raw = data.read(n)
        np.testing.assert_array_equal(raw["order"], memory["order"], strict=True)
        if np.asarray(raw["directRepeats"]).shape or raw["directRepeats"] != 512:
            raise ValueError("Unexpected direct timing repetitions")
        rows.append(validate(raw, public["future"], memory["choice"]))
    return {
        "run": 8767,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8763, 8764, 8765, 8766)],
        "arms": data.ARMS,
        "layout": "Model, arrival mode, method, policy, reservation. Decisions verified before joining outcomes. Matches count identical sequential and batch predictions out of 256 per method.",
    }, {k: np.stack([row[k] for row in rows]) for k in rows[0]}


if __name__ == "__main__":
    data.io.save(data.file(8767, "policy"), *report())
