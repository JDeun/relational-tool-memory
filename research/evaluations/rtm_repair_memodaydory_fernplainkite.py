import json

import numpy as np
import rtm_repair_memodaydory_coastlilacauk as baseline
from rtm_repair_memodaydory_rubycedartern import brier

SEEDS = range(406501001, 406501009)


class Future:
    name = "current_and_future"

    def scores(self, current, forecast):
        bonus = np.array([brier(p) for p in forecast])
        scores = current + bonus
        picked = baseline.prefer(scores, int(current.argmax()))
        assert (
            current.max() - current[picked]
            <= bonus[picked] - bonus[current.argmax()] + 1e-12
        )
        return scores.tolist()


def study(seeds):
    return baseline.study(seeds, Future())


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
