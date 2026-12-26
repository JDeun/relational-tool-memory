"""R2213–2215. Compare two reads after equalizing elapsed time at training too."""

import sys
from pathlib import Path

import rtm_carry_online_current_elapsed as elapsed
import torch

base = elapsed.trial
PATH = base.PATH.with_name("rtm-autoresearch-2215-age.npz")
WEIGHTS = base.PATH.with_name("rtm-autoresearch-2214-age-weights.npz")


def pairs(x, use):
    rows = base.pairs(x, use)
    rows[:, 1] = elapsed.time_only(rows)
    assert torch.equal(rows[:, 0, 1, 6], rows[:, 1, 1, 6])
    return rows


OPTIONS = {"pair_builder": pairs, "weights_path": WEIGHTS, "output": PATH}

if __name__ == "__main__":
    torch.set_num_threads(4)
    base.main(Path(sys.argv[1]), sys.argv[2], **OPTIONS)
