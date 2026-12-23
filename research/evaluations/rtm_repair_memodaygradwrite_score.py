"""R9090. Compare two fitted updates conditional on identical sign observations."""

import numpy as np
import rtm_repair_memodaygradwrite_data as data


def grade(raw, policy, labels):
    prediction = policy["pred"]
    if prediction.shape != (3, 8, 2, 64, 4) or labels.shape != (64, 4):
        raise ValueError("Incomplete paired panel")
    target = (2 * labels - 1) * policy["direction"][0, :, :, None] > 0
    np.testing.assert_array_equal(target[0], ~target[1])
    correct = prediction == target
    both = correct.all(2).sum((-1, -2))
    flip = (prediction[:, :, 0] != prediction[:, :, 1]).sum((-1, -2))
    grouped = correct.reshape(3, 8, 2, 32, 8).sum((2, 4))
    hits = grouped.sum(-1)
    idx = np.random.default_rng(909005).integers(32, size=(4096, 32))
    diff = grouped[:, 1:2] - grouped
    ci = np.moveaxis(
        np.quantile(diff[..., idx].sum(-1), [0.025, 0.975], axis=-1), 0, -1
    )
    err = np.max(np.abs(raw["train_jac"][:, :2].astype(float) - raw["train_numeric"]))
    derivative = err <= 0.02
    restored = np.array_equal(policy["scores"][0], policy["scores"][2])
    wins = (hits[0, 1] - hits[0] >= 8) & (ci[0, :, 0] > 0)
    return {
        "hits": hits,
        "both": both,
        "flipped": flip,
        "ci": ci,
        "maxError": np.array(err),
        "derivative": np.asarray(derivative),
        "useful": np.asarray(
            derivative and restored and wins[2] and both[0, 1] >= both[0, 2]
        ),
        "unique": np.asarray(
            derivative and restored and wins[[0, 3, 4, 5, 6, 7]].all()
        ),
    }


def report():
    return {
        "run": 9090,
        "registration": data.REG,
        "arms": data.ARMS,
        "sources": [data.PINS[n] for n in (9086, 9088, 9089)],
        "seed": 909005,
        "layout": "Intervals on changes in number correct, 32 policy clusters keeping both tenants, languages and reports.",
    }, grade(data.read(9088), data.read(9089), data.labels())


if __name__ == "__main__":
    data.io.save(data.file(9090, "score"), *report())
