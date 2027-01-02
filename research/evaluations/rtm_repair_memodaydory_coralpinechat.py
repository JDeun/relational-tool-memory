import json

import numpy as np
import rtm_repair_memodaydory_sandbirchauk as baseline

SEEDS = range(408301001, 408301009)


class Future:
    """Score the two public readouts before receiving the extra reply."""

    name = "past_brier"

    def scores(self, now, panels):
        gains = baseline.gains(panels)[1]
        x, y = panels[:, :, 0], panels[:, :, 1]
        a, b = x.sum(-1, keepdims=True), y.sum(-1, keepdims=True)
        distance = (baseline.divide(x, a) - baseline.divide(y, b)) ** 2
        check = (a * b * distance).sum(-1).mean(-1)
        assert np.max(abs(gains - check)) < 1e-10
        return gains.tolist()


def study(seeds):
    return baseline.study(seeds, Future())


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
