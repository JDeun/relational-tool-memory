"""R8827. Route from only two receipts, a version flag and the observed response."""

import numpy as np
import rtm_repair_memodayplatform_data as data


def shuffle(seed):
    rng = np.random.default_rng(seed)
    return np.stack([rng.permutation(8) for _ in range(8)])


def route(histories, changed, calls, probe, ties):
    if probe.shape != (64, 3) or not (calls.reshape(8, 8).sum(1) == 3).all():
        raise ValueError("One observation panel with three calls per template required")
    used = calls.astype(bool)
    np.testing.assert_array_equal(probe[~used], -1)
    if not (probe[used, :2] == probe[used, 2, None]).any(1).all():
        raise ValueError("Unknown platform number")
    implied = histories[..., 2] == histories[..., 1]
    bit = np.where(used, probe[:, 2] == probe[:, 1], implied[:, 0]).astype(np.int64)
    weight = calls + (1 - changed) * (2 * (implied == bit[:, None]).sum(1) - 2)
    masks = np.zeros((3, 64), dtype=np.int64)
    masks[0] = calls
    for block, perm in enumerate(ties):
        ids = 8 * block + perm
        rank = ids[np.argsort(-weight[ids], kind="stable")]
        masks[1, ids[:3]] = 1
        masks[2, rank[:3]] = 1
    return bit, masks, weight


def report():
    obs = data.read(8826)
    ties = shuffle(882604)
    rows = [
        route(obs["histories"], obs["changed"], obs["calls"], panel, ties)
        for panel in obs["probe"]
    ]
    return {
        "run": 8827,
        "registration": data.REG,
        "sources": [data.PINS[8826]],
        "seeds": [882604, 882605],
        "layout": "Each row computed without other regimes or true sources. Choice, checked/uniform/consensus pair flags, evidence weight. Timing order per group of eight.",
    }, {
        k: np.stack(v)
        for k, v in zip(
            ("choice", "paired", "weight"), zip(*rows, strict=True), strict=True
        )
    } | {"order": shuffle(882605)}


if __name__ == "__main__":
    data.io.save(data.file(8827, "extra"), *report())
