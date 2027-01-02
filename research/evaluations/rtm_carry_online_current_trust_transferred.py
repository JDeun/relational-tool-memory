"""R2457–2459. Read only the frozen verification features on the larger backbones."""

import sys
from pathlib import Path

import numpy as np
import rtm_carry_online_current_trust_port as port
import torch

PATH = port.DATA.with_name("rtm-autoresearch-2455-responses.npz")
FILES = {
    "2B": "2457-response-2b",
    "olmo-1b": "2458-response-olmo",
    "gemma-e2b": "2459-response-gemma",
}


def run(path, name, lock):
    assert port.model.sha(PATH) == lock and port.model.sha(port.WEIGHTS) == port.LOCK
    with np.load(PATH) as f, np.load(port.WEIGHTS) as w:
        x = f["x"]
        assert name in FILES and x.shape == (256, 9, 4, 2, 8)
        result = port.transfer(path, name, x, w["internal"])
    result.update(input=np.array(lock), weights=np.array(port.LOCK))
    return result


if __name__ == "__main__":
    torch.set_num_threads(4)
    port.model.save(Path(sys.argv[3]), run(Path(sys.argv[1]), sys.argv[2], sys.argv[4]))
