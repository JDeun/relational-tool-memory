"""Post-hoc count of repairs and regressions from one extra current receipt."""

import numpy as np
import rtm_repair_memodayrepeat_data as repeat
import rtm_repair_memodaythird_data as initial
from rtm_repair_memodaythird_grade import ARMS


def changes(choice, target, selected):
    """Partition the 2,048 selected orders separately for each frozen reader."""
    correct = choice == target[None, None, :, None]
    before = correct[:, :, :, 3]
    after = correct[:, :, :, 0]
    np.testing.assert_array_equal(
        choice[:, :, ~selected, 0], choice[:, :, ~selected, 3]
    )
    repaired = ~before & after
    damaged = before & ~after
    still_wrong = (~before) & (~after) & (choice[:, :, :, 0] != choice[:, :, :, 3])
    bins = np.stack([x.sum(-1) for x in (repaired, damaged, still_wrong)], axis=-1)
    if (bins.sum(-1) > selected.sum()).any():
        raise ValueError("More changes than additional probes")
    return bins


def report(dataset, base):
    if ARMS[0] != "internalGain" or ARMS[3] != "internalTwo":
        raise ValueError("Unexpected arm ordering")
    public = dataset.read(base)
    choice = dataset.read(base + 4)["choice"]
    score = dataset.read(base + 5)
    bins = changes(choice, score["target"], public["selected"][0])
    np.testing.assert_array_equal(
        bins[:, :, 0] - bins[:, :, 1],
        score["counts"][0, :, :, 0] - score["counts"][0, :, :, 3],
    )
    return bins


if __name__ == "__main__":
    print(
        "panel, backbone, training replicate, repaired, damaged, changed but still wrong"
    )
    for data, base in ((initial, 8476), (repeat, 8483)):
        for name, bins in zip(data.MODELS, report(data, base), strict=True):
            for i, row in enumerate(bins):
                print(base, name, i, *row)
