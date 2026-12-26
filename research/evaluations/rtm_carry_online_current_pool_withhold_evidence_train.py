"""R2825. Training split of the observed, opposite and hidden response calculation."""

import rtm_carry_online_current_pool_withhold_evidence as data
import torch

PATH = data.PATH.with_name("rtm-autoresearch-2825-evidence-train.npz")

if __name__ == "__main__":
    torch.set_num_threads(1)
    assert not PATH.exists()
    data.model.save(PATH, data.prepare(training=True))
