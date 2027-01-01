import json

import numpy as np
import rtm_repair_memodaydory_sandbirchauk as baseline

SEEDS = range(408501001, 408501009)


def robust_score(now, panels):
    """Require an improvement over every immediate winner on both tasks."""
    top = now.max()
    winners = now >= top - 1.0e-12
    x, y = panels[:, :, 0], panels[:, :, 1]
    a, b = x.sum(-1, keepdims=True), y.sum(-1, keepdims=True)
    delta = baseline.divide(x, a) - baseline.divide(y, b)
    values = (a * b * delta**2).sum(-1)
    assert np.max(abs(values.mean(-1) - baseline.gains(panels)[1])) < 1.0e-10
    reference = values[winners].max(0)
    score = now - top + (values - reference).min(-1)
    score[winners] = 0.0
    return score


class Future:
    name = "both_readouts"

    def scores(self, now, panels):
        return robust_score(now, panels).tolist()


def study(seeds):
    return baseline.study(seeds, Future())


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
