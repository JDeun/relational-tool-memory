"""R2151. Delayed intervention utility is a training-only label."""

import numpy as np
import rtm_carry_online_current_review_score as review
import torch

trial = review.trial
inputs = trial.inputs
model = trial.model
PATH = trial.PATH.with_name("rtm-autoresearch-2151-utility.npz")
SOURCE = "16f1cb7b7857ddcc4e68cd40624b2ace18b3ba6cf3d541fc023f625a95a903ad"
SELECTION = "d1b26fd48d8c4b5d584f5aae475945cba28c87c91e14a6209c976975dcd9ebdd"


def features(x):
    observed = x[..., 0, :, :]
    experience = observed[..., 0, :]
    state = observed[..., 1, :]
    opposite = x[..., 1, 0, 7]
    delta = experience[..., 7] - opposite
    v = experience[..., 5] * np.square(delta)
    relation = np.stack(
        [
            state[..., 0],
            state[..., 1],
            state[..., 3],
            state[..., 4],
            opposite,
            delta,
            state[..., 6],
            v,
        ],
        axis=-1,
    )
    return np.stack([experience, relation], axis=-2)


def reward(base, fixed, y, steps):
    # A repair at t cannot affect the outputs at t and t+1.
    gain = (base - y) ** 2 - (fixed - y) ** 2
    return (
        np.sum(gain * (np.arange(64) >= steps[..., None] + 2), axis=-1) - review.PRICE
    )


def targets():
    y = inputs.pair.base.training_targets().numpy()
    with np.load(inputs.PATH) as f:
        idx, flips, steps, base = (f[k] for k in ("idx", "flips", "steps", "stats"))
    result = np.empty((128, 9, 8))
    for i, ((args, slots, bits), masks) in enumerate(
        zip(inputs.timeline.training_rows(), flips, strict=True)
    ):
        np.testing.assert_array_equal(steps[i], args[3])
        preds = {int(m): base[idx[i, j, 0], :, 2] for j, m in enumerate(masks)}
        for m in inputs.keys(masks, True):
            if m not in preds:
                delivered = bits ^ inputs.old.mix.MASKS[m]
                value, _ = inputs.twin.compact.compact(
                    args, slots, delivered, buckets=4, assign=inputs.old.partition
                )
                preds[m] = value[1]
        for j, m in enumerate(masks):
            alt = np.stack([preds[int(m) & ~(1 << a)] for a in range(8)])
            result[i, j] = reward(preds[int(m)], alt, y[i], steps[i])
        if (i + 1) % 32 == 0:
            print("utility", i + 1, flush=True)
    assert np.isfinite(result).all()
    no = (inputs.old.mix.MASKS[flips] == 0) | (steps[:, None, :] >= 62)
    np.testing.assert_array_equal(result[no], -review.PRICE)
    return result


def validate(doc):
    assert model.sha(inputs.PATH) == str(doc["input"]) == SOURCE
    assert model.sha(trial.select.PATH) == str(doc["selection"]) == SELECTION
    with np.load(inputs.PATH) as f, np.load(trial.select.PATH) as g:
        assert float(doc["cut"]) == float(g["cuts"][3])
        for key, name in (("", "train"), ("test_", "values")):
            idx = f[key + "idx"][..., 0]
            v = features(f[key + "x"][idx])
            assert np.isfinite(v).all() and abs(v).max() < 1 + 1e-8
            np.testing.assert_array_equal(v, doc[key + "x"])
            np.testing.assert_allclose(v[..., 1, 7], g[name][3], rtol=0, atol=1e-12)
            np.testing.assert_array_equal(
                (v[..., 1, 7] >= doc["cut"]), g[name][3] >= doc["cut"]
            )
    assert doc["reward"].shape == (128, 9, 8) and np.isfinite(doc["reward"]).all()


def prepare():
    assert (
        model.sha(inputs.PATH) == SOURCE and model.sha(trial.select.PATH) == SELECTION
    )
    with np.load(inputs.PATH) as f, np.load(trial.select.PATH) as g:
        doc = {
            key + "x": features(f[key + "x"][f[key + "idx"][..., 0]])
            for key in ("", "test_")
        }
        doc.update(
            input=np.array(SOURCE), selection=np.array(SELECTION), cut=g["cuts"][3]
        )
    doc["reward"] = targets()
    validate(doc)
    return doc


if __name__ == "__main__":
    torch.set_num_threads(1)
    model.save(PATH, prepare())
