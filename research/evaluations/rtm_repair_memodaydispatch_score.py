"""R9084. Preserve twin worlds when comparing shared and local interventions."""

import numpy as np
import rtm_repair_memodaydispatch_data as data


def totals(pred, source, truth):
    target = truth[np.arange(64), :, source]
    different = truth[..., 0] != truth[..., 1]
    if different.sum() != 128 or not np.array_equal(
        (target[:, :, 0] != target[:, :, 1]),
        np.broadcast_to(different, target[:, :, 0].shape),
    ):
        raise ValueError("Expected exactly 128 complementary and 128 shared targets")
    correct = pred == target[:, :, :, None, None]
    return np.stack(
        [correct[..., mask].sum(-1) for mask in (different, ~different)], axis=-1
    )


def grade(counts, choice, source):
    if counts.shape != (96, 4, 2, 2, 8, 2):
        raise ValueError("Incomplete matched counts")
    paired = counts.mean(2)
    rng = np.random.default_rng(908405)
    draws = rng.integers(96, size=(4096, 96))
    delta = paired[:, :, :, :1] - paired
    means = paired.mean(0)
    gain = delta.mean(0)
    weights = np.stack([np.bincount(ix, minlength=96) for ix in draws])
    boot = (weights @ delta.reshape(96, -1) / 96).reshape(4096, *gain.shape)
    ci = np.moveaxis(np.quantile(boot, [0.025, 0.975], axis=0), 0, -1)
    wins = (gain[0, :, :, 0] >= 2) & (ci[0, :, :, 0, 0] > 0)
    useful = (
        wins[:, 1:3].all()
        and np.all(gain[0, :, 1, 0] >= 8)
        and np.all(gain[3, :, 1, 0] >= -2)
    )
    return {
        "counts": counts,
        "mean": means,
        "ci": ci,
        "gain": gain,
        "useful": np.asarray(useful),
        "unique": np.asarray(wins[:, 4:7].all()),
        "sourceAccuracy": (choice == source[..., None, :]).mean((0, 2, 4)),
    }


def report():
    obs, policy = data.read(9081), data.read(9083)
    counts = totals(policy["pred"], obs["source"], data.truth())
    return {
        "run": 9084,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8927, 9081, 9083)],
        "seed": 908405,
        "arms": data.ARMS,
        "layout": "Mean number correct out of 128 by environment, backbone, policy and slice (opposite, same). Resample the 96 independent source assignments, retaining both twins and every common question.",
    }, grade(counts, policy["choice"], obs["source"])


if __name__ == "__main__":
    data.io.save(data.file(9084, "score"), *report())
