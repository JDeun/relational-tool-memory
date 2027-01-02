"""R2125. Extract current recovery statistics from training histories only."""

import numpy as np
import rtm_carry_online_delay as trace
import torch

model = trace.trial.model
PATH = trace.PATH.with_name("rtm-autoresearch-2125-current-train.npz")


def prepare():
    lock = model.sha(trace.timeline.PATH)
    assert lock == trace.trial.prior.LOCK
    values = trace.pack(trace.timeline.training_rows(), prefix="")
    return {"source": np.array(lock), "values": values}


if __name__ == "__main__":
    torch.set_num_threads(1)
    model.save(PATH, prepare())
