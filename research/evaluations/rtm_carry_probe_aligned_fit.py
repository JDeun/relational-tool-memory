"""R1888. Change only the training confirmations and keep R1882 training budgets."""

import json
import sys
from pathlib import Path

import numpy as np
import rtm_carry_probe_aligned_data as data
import rtm_carry_probe_temporal as study
import torch

PATH = data.PATH.with_name("rtm-autoresearch-1888-aligned-fit.npz")
TIMES = PATH.with_name("rtm-autoresearch-1888-times.json")
LOCK = "b02a6eb356e1d897f7fbe94dfe7b764c11fcabe7d02dd2f12794b9fe3ddf3177"
BASE = "4edaad708d7b865539561b32be86f8e08181c352dcd0c778b3603091c4319c62"


def prepare(path):
    assert study.sha(study.PATH) == BASE and study.sha(data.acquire.PATH) == data.LOCK
    params = (data.PATH, LOCK, data.LOCK)
    x, b, y = study.training()
    x2, b2, y2 = study.training(*params)
    assert torch.equal(y, y2) and not torch.equal(x, x2) and not torch.equal(b, b2)
    doc, times = study.prepare(path, training_data=params)
    with np.load(study.PATH, allow_pickle=False) as old:
        for k in ("held", "names", "lag", "ordinary", "checkNames", "schedule"):
            np.testing.assert_array_equal(doc[k], old[k])
    doc["prior"] = np.array(BASE)
    return doc, times


if __name__ == "__main__":
    torch.set_num_threads(4)
    doc, times = prepare(Path(sys.argv[1]))
    if not PATH.exists():
        with PATH.open("xb") as f:
            np.savez_compressed(f, **doc)
        with TIMES.open("x") as f:
            json.dump(times, f, sort_keys=True, allow_nan=False)
    with np.load(PATH, allow_pickle=False) as f:
        for k, v in doc.items():
            np.testing.assert_array_equal(f[k], v)
    print(study.sha(PATH), doc["checks"])
