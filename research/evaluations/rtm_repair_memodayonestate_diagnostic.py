"""Read-only post hoc diagnostics for the R8782 one-state heads."""

import json
from time import perf_counter

import numpy as np
import rtm_repair_memodayonestate_data as data
from rtm_repair_memodayonestate_policy import fit, predict


def _counts(pred, offers):
    """Count success on both instructions separately from changes in answer."""
    joint, flips = [], []
    for a, b in ((0, 0), (1, 2), (3, 4)):
        right = (pred[:, a] == offers[..., 0]) & (pred[:, b] == offers[..., 1])
        joint.append(int(right.sum()))
        flips.append(int(np.count_nonzero(pred[:, a] != pred[:, b])))
    return joint, flips


def _diagnose(public, raw, lock, i):
    train, future = public["train"], public["future"]
    states = raw["trainHidden"]
    means, weights = lock[f"means{i}"], lock[f"weights{i}"]
    durations = []
    for _ in range(3):
        start = perf_counter()
        fresh_means, fresh_weights = fit(states, train)
        durations.append(perf_counter() - start)
        for fresh, archived in ((fresh_means, means), (fresh_weights, weights)):
            np.testing.assert_allclose(
                fresh, archived, rtol=1e-9, atol=1e-9, equal_nan=False
            )

    allowed = np.sort(train, axis=-1)
    test_allowed = np.sort(future, axis=-1)
    training = []
    for arm, head in enumerate((0, 1, 1, 2, 2)):
        training.append(predict(states[:, arm], means[head], weights[head], allowed))
        replay = predict(
            raw["hidden"][:, arm], fresh_means[head], fresh_weights[head], test_allowed
        )
        np.testing.assert_array_equal(replay, lock["pred"][i, :, arm])
    train_joint, _ = _counts(np.stack(training, axis=1), train)
    test_joint, flips = _counts(lock["pred"][i], future)
    native_joint, native_flips = _counts(lock["native"][i], future)
    return {
        "trainJoint": train_joint,
        "testJoint": test_joint,
        "nativeTestJoint": native_joint,
        "testFlips": flips,
        "nativeTestFlips": native_flips,
        "fitSeconds": durations,
        "bytesPerHead": [
            m.nbytes + w.nbytes for m, w in zip(means, weights, strict=True)
        ],
    }


def report():
    public, lock = data.read(8778), data.read(8782)
    return {
        "heads": ["off", "internal", "explicit"],
        "trainOrders": int(public["train"][..., 0].size),
        "testOrders": int(public["future"][..., 0].size),
        "layout": (
            "Post hoc counts per head. Joint requires both instructions correct. "
            "Flips count changed answers when switching instructions. "
            "Bytes include the centering mean and weights. Each fitSeconds entry "
            "times one CPU fit of all three heads on preloaded arrays, excluding "
            "state extraction, loading, prediction and checks."
        ),
        "models": {
            name: _diagnose(public, data.read(8780 + i), lock, i)
            for i, name in enumerate(data.MODELS)
        },
    }


def main():
    print(json.dumps(report(), sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
