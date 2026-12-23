"""R9147. Require more fully correct pairs when reducing common responses."""

import numpy as np
import rtm_repair_memodaypairedloss_data as data


def bounds(diff, draw):
    values = diff[..., draw].sum(-1)
    return np.moveaxis(np.quantile(values, [0.025, 0.975], axis=-1), 0, -1)


def grade(policy, truth, general):
    signs = policy["direction"]
    pred = policy["pred"]
    if (
        pred.shape != (3, 10, 2, 64, 4)
        or not np.isin(pred, [0, 1]).all()
        or not np.array_equal(signs[:, 0], -signs[:, 1])
    ):
        raise ValueError("Expected paired binary actions and opposite relations")
    target = signs[0, :, :, None] * (2 * truth - 1) > 0
    hit = pred == target
    by = hit.reshape(3, 10, 2, 32, 8).sum((2, 4))
    pair = hit.all(2).reshape(3, 10, 32, 8).sum(-1)
    hits = by.sum(-1)
    both = pair.sum(-1)
    wrong = (~hit).all(2).sum((-1, -2))
    same = (pred[:, :, 0] == pred[:, :, 1]).sum((-1, -2))
    np.testing.assert_array_equal(both + wrong + same, np.full((3, 10), 256))
    draw = np.random.default_rng(914705).integers(32, size=(4096, 32))
    ci = bounds(by[:, :1] - by, draw)
    both_ci = bounds(pair[:, 0] - pair[:, -1], draw)
    restored = np.array_equal(
        policy["scores"][0], policy["scores"][2]
    ) and np.array_equal(signs[0], signs[2])
    stable = (
        general.shape == (24, 4)
        and not general[:, :2].any()
        and np.array_equal(general[:, 2], general[:, 3])
    )
    improved = (
        same[0, -1] - same[0, 0] >= 8
        and both[0, 0] - both[0, -1] >= 4
        and both_ci[0, 0] > 0
        and hits[0, 0] >= hits[0, -1] - 4
    )
    useful = (
        hits[0, 0] >= hits[0, 7] - 4
        and hits[0, 0] >= hits[0, 1] + 80
        and both[0, 0] >= 192
        and restored
        and stable
    )
    unique = (
        ((hits[0, 0] - hits[0, 1:9] >= 8) & (ci[0, 1:9, 0] > 0)).all()
        and restored
        and stable
    )
    return {
        "hits": hits,
        "both": both,
        "wrong": wrong,
        "same": same,
        "ci": ci,
        "both_ci": both_ci,
        "restored": np.asarray(restored),
        "general": np.asarray(stable),
        "improved": np.asarray(improved),
        "useful": np.asarray(useful),
        "unique": np.asarray(unique),
    }


def report():
    return {
        "run": 9147,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (9144, 9145, 9146)],
        "seed": 914705,
        "arms": data.ARMS,
        "layout": "Total hits out of 512. Both right, both wrong and identical actions partition the 256 pairs. Paired 95% intervals on internal minus each control for hits and internal minus previous reader for both correct.",
    }, grade(data.read(9146), data.labels(), data.read(9145)["general"])


if __name__ == "__main__":
    data.io.save(data.file(9147, "score"), *report())
