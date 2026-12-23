"""R9012 supplement. Both pre-grade ambiguity exclusions, no change to scoring."""

import numpy as np
import rtm_repair_memodaypacked_data as data


def exclusions(pred, target):
    if pred.shape != (2, 6, 4, 64, 4) or target.shape != (4, 64, 4):
        raise ValueError(
            "Expected paired models, paths, environments, questions and reports"
        )
    result = {}
    for exclude in ((), (42, 43), (42, 43, 50, 51, 52, 53)):
        keep = ~np.isin(np.arange(64), exclude)
        correct = (pred == target)[:, :, :, keep, :]
        counts = correct.sum((2, 3, 4))
        result[correct[0, 0].size] = counts, counts - counts[:, :1]
    return result


if __name__ == "__main__":
    target = data.labels(data.read(9007)["seeds"])
    for n, (hits, diff) in exclusions(data.read(9011)["pred"], target).items():
        print(n, hits.tolist(), diff.tolist())
