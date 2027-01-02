"""R8807. Evaluate the frozen R8782 heads on matched held-out orders."""

import numpy as np
import rtm_repair_memodayfactor_data as data
import rtm_repair_memodayonestate_data as training
from rtm_repair_memodayonestate_policy import predict


def decode(scores, allowed):
    pair = np.take_along_axis(scores, allowed, axis=-1)
    return np.where(
        pair[..., 1] > pair[..., 0], allowed[..., 1], allowed[..., 0]
    ).astype(np.int64)


def apply(hidden, means, weights, allowed):
    axis = hidden.ndim - 3
    return np.stack(
        [
            predict(
                hidden.take(j, axis=axis),
                means[k],
                weights[k],
                np.broadcast_to(allowed, hidden.shape[:axis] + allowed.shape[-2:]),
            )
            for j, k in enumerate((0, 1, 1, 2, 2, 1, 1)[: hidden.shape[axis]])
        ],
        axis=axis,
    )


def panel(raw, train_h, train, offers, means, weights):
    train_pred = apply(train_h, means, weights, np.sort(train, axis=-1))
    joint = np.asarray(
        [
            np.sum(
                (train_pred[:, a] == train[..., 0])
                & (train_pred[:, b] == train[..., 1])
            )
            for a, b in ((0, 0), (1, 2), (3, 4))
        ]
    )
    allowed = np.sort(offers, axis=-1)
    pred = apply(raw["hidden"], means, weights, allowed)
    native = decode(raw["scores"], allowed[None, :, None])
    diff = raw["scores"][:, :, (1, 3)].astype(float) - raw["scores"][:, :, (2, 4)]
    contrast = decode(np.stack([diff, -diff], 3), allowed[None, :, None, None])
    return pred, native, contrast, joint


def report():
    train, prior = map(training.read, (8778, 8782))
    future = data.read(8803)["future"]
    rows = [
        panel(
            data.read(8805 + i),
            training.read(8780 + i)["trainHidden"],
            train["train"],
            future,
            prior[f"means{i}"],
            prior[f"weights{i}"],
        )
        for i in range(2)
    ]
    return {
        "run": 8807,
        "registration": data.REG,
        "sources": [
            data.PINS[n] for n in (8778, 8780, 8781, 8782, 8803, 8804, 8805, 8806)
        ],
        "layout": "Predictions by cell and model. Fixed R8782 heads have no selected-source input. Contrast uses two source states and orientation.",
    }, {
        **{
            k: np.stack([r[j] for r in rows], axis=1)
            for j, k in enumerate(("pred", "native", "contrast"))
        },
        "trainJoint": np.stack([r[3] for r in rows]),
    }


if __name__ == "__main__":
    data.io.save(data.file(8807, "policy"), *report())
