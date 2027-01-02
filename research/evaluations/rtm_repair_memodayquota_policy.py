"""R8867. Choose a report path from the two receipts and version flag alone."""

import numpy as np
import rtm_repair_memodaynotice_data as notice
import rtm_repair_memodayquota_data as data


def allocate(histories, changed):
    if (
        histories.shape != (64, 2, 3)
        or changed.shape != (64,)
        or not np.isin(changed, [0, 1]).all()
    ):
        raise ValueError("Expected two receipts and one version flag per policy")
    matches = histories[:, :, :2] == histories[:, :, 2, None]
    if not (matches.sum(-1) == 1).all():
        raise ValueError("Unknown or ambiguous receipt")
    src = matches[..., 1]
    uncertain = (changed.astype(bool) | (src[:, 0] != src[:, 1])).astype(np.int64)
    w = np.zeros((10, 64, 4))
    w[:4] = np.eye(4)[:, None, :]
    for start, prob in ((4, uncertain), (7, uncertain.mean())):
        for column in (1, 2, 3):
            w[start + column - 1, :, column] = prob
            w[start + column - 1, :, 0] = 1 - prob
    return {"uncertain": uncertain, "weights": w}


def report():
    obs = notice.read(8853)
    return {
        "run": 8867,
        "registration": data.REG,
        "sources": [data.PINS[8853]],
        "arms": data.ARMS,
        "layout": "Weights by route, policy and direct/internal/explicit/off. Uniform routes are marginal probabilities for fixed-size sampling without replacement.",
    }, allocate(obs["histories"], obs["changed"])


if __name__ == "__main__":
    data.io.save(data.file(8867, "policy"), *report())
