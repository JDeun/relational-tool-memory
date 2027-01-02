"""R2229–2230. Start with a randomized review, then use the original selector."""

import sys
from pathlib import Path

import rtm_carry_online_current_explore as data
import torch

base = data.base
PATH = base.PATH.with_name("rtm-autoresearch-2230-explore.npz")
WEIGHTS = base.PATH.with_name("rtm-autoresearch-2229-explore-weights.npz")
OPTIONS = {"pair_builder": data.age.pairs, "weights_path": WEIGHTS, "output": PATH}


def first_batch(doc):
    # Reference lookup precedes subsampling. Never reset the delay at sampled rows.
    pairs, use, p, q = base.batch(doc, "", data.age.pairs)
    mask = torch.from_numpy(doc["mask"])
    rows = pairs[mask[use]]
    assert len(rows) == int(mask.sum())
    torch.testing.assert_close(rows[:, 0], torch.from_numpy(doc["x"])[mask])
    return rows, mask, p, q


def main(path, lock):
    original = data.data.load(data.scalar.LOCK)
    training = data.load(lock, original)
    first = first_batch(training)
    assert len(first[0]) == data.BUDGET
    base.main(path, data.scalar.LOCK, first_pass=(lock, first), **OPTIONS)


if __name__ == "__main__":
    torch.set_num_threads(4)
    main(Path(sys.argv[1]), sys.argv[2])
