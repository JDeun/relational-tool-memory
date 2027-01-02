"""R8757. Freeze both sources on unseen text, prior to querying true lockers."""

import numpy as np
import rtm_repair_memodaytransfer_data as data
from rtm_repair_memodaydifference_policy import choose


def report():
    obs, ep = data.read(8753), data.read(8754)
    allowed = np.sort(obs["future"], axis=2)
    outputs = []
    for i in range(2):
        raw = data.read(8755 + i)
        scores = raw["scores"]
        single = raw["singleScores"]
        if scores.shape != (64, 7, 5, 8) or single.shape != (8, 5, 5, 8):
            raise ValueError("Unexpected branch shape")
        pred = choose(scores, allowed)
        singleScores = scores[::8].copy()
        singleScores[:, [1, 2, 3, 4, 0]] = single
        repeated = scores.copy()
        repeated[::8] = singleScores
        checks = choose(repeated, allowed)
        eq = np.testing.assert_array_equal
        eq(raw["direct"], obs["future"][np.arange(64), :, ep["choice"]])
        eq(ep["all"], obs["choice"])
        outputs.append(
            {
                "pred": pred,
                "singleMatch": (
                    checks[1, [1, 3, 4], ::8] == pred[1, [1, 3, 4], ::8]
                ).sum((1, 2, 3)),
                "choices": np.take_along_axis(
                    pred[1, :, None], ep["all"][None, :, :, None, None], axis=-1
                )[..., 0],
                "delta": raw["stateDelta"].max(1),
                "vocab": raw["vocabDelta"],
            }
        )
    return {
        "run": 8757,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in range(8753, 8757)],
        "layout": "Model, mask, method, policy, order, source. Scores decoded unchanged from R8750. No clean labels.",
    }, {
        "allowed": allowed,
        **{k: np.stack([v[k] for v in outputs]) for k in outputs[0]},
    }


if __name__ == "__main__":
    data.io.save(data.file(8757, "policy"), *report())
