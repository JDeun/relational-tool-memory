"""R2159. Same reader, features and optimizer with a conditional reward."""

import sys
from pathlib import Path

import rtm_carry_online_current_conditional as reward
import torch

run = reward.run
PATH = reward.PATH.with_name("rtm-autoresearch-2159-conditional-stopping.npz")
TIME = PATH.with_suffix(".json")
WEIGHTS = PATH.with_name("rtm-autoresearch-2159-conditional-weights.npz")
OPTIONS = {"loader": reward.load, "weights_path": WEIGHTS, "output": PATH}


if __name__ == "__main__":
    torch.set_num_threads(4)
    run.fit.main(Path(sys.argv[1]), sys.argv[2], timing=TIME, **OPTIONS)
