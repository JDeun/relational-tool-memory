"""R8811. Score fixed one-cache corrections against uncorrected reads."""

import numpy as np
import rtm_repair_memodayfactor_data as factor
import rtm_repair_memodayoffset_data as data
import rtm_repair_memodayonestate_data as prior
from rtm_repair_memodayfactor_score import summarize
from rtm_repair_memodayoffset_policy import predict


def training(train, scores, offsets):
    allowed = np.sort(train, axis=-1)[:, None]
    predictions = predict(scores, offsets[[0, 1, 1, 2, 2], None, :], allowed)
    return np.array(
        [
            (
                (predictions[:, a] == train[..., 0])
                & (predictions[:, b] == train[..., 1])
            ).sum()
            for a, b in ((0, 0), (1, 2), (3, 4))
        ]
    )


def decisions(result):
    hits, joint = result["hits"][3], result["joint"][3]
    return {
        "transfer": (joint[:, 1] - joint[:, 4] >= 13) & (hits[:, 1] >= hits[:, 4]),
        "adopt": result["passed"].all(0),
    }


def report():
    fitted = data.read(8810)
    train = prior.read(8778)["train"]
    counts = np.stack(
        [
            training(train, prior.read(8780 + i)["trainScores"], matrix)
            for i, matrix in enumerate(fitted["offsets"])
        ]
    )
    obs, ep, qwen, gemma, original = map(factor.read, range(8803, 8808))
    lock = {**original, "pred": fitted["pred"], "trainJoint": counts}
    result = summarize(
        obs["future"], ep["choice"], (qwen, gemma), lock, factor.labels()
    )
    return {
        "run": 8811,
        "registration": data.REG,
        "sources": [
            data.PINS[n] for n in (8778, 8780, 8781, 8803, 8804, 8805, 8806, 8807, 8810)
        ],
        "layout": "R8808 layout with digit offsets in place of learned heads. Training gap uses full fit. Effects and wording checks are descriptive here. Transfer uses cell 11, adoption requires all four cells.",
    }, {**result, **decisions(result)}


if __name__ == "__main__":
    data.io.save(data.file(8811, "score"), *report())
