"""R8750. Freeze counterfactual choices with and without unordered candidate sets."""

import numpy as np
import rtm_repair_memodaydifference_data as data


def choose(scores, allowed):
    if (
        scores.shape != (64, 7, 5, 8)
        or allowed.shape != (64, 4, 2)
        or not np.all(allowed[:, :, 1] > allowed[:, :, 0])
    ):
        raise ValueError("Invalid counterfactual input")
    ordered = scores[:, :, :4].transpose(1, 0, 2, 3).astype(np.float64)
    off = ordered[[0, 0]]
    copy, explicit = ordered[1:3], ordered[3:5]
    values = np.stack(
        [copy, copy - copy[::-1], explicit, explicit - explicit[::-1], off]
    )
    allowed_mask = (np.arange(8) == allowed[..., None]).any(-2)
    decisions = np.stack(
        (values.argmax(-1), np.where(allowed_mask, values, -np.inf).argmax(-1))
    )
    return decisions.transpose(0, 1, 3, 4, 2)


def report():
    allowed = np.sort(data.prior.read(8743)["future"], axis=2)
    pred = np.stack(
        [choose(data.prior.read(n)["scores"], allowed) for n in (8745, 8746)]
    )
    return {
        "run": 8750,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8743, 8745, 8746)],
        "arms": data.ARMS,
        "layout": "Model, full or pair, method, policy, order, instruction. Pair decoding sees a sorted set only. No evaluation target.",
    }, {"pred": pred, "allowed": allowed}


if __name__ == "__main__":
    data.io.save(data.file(8750, "policy"), *report())
