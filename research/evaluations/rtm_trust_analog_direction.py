"""R1846. Supervise the direction of the odds change on controlled excursions."""

import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import rtm_trust_analog_supervise as aux
import torch

mem, tilt = aux.mem, aux.tilt
PATH = mem.data.root / "rtm-autoresearch-1846-direction.npz"
TIMES = mem.data.root / "rtm-autoresearch-1846-times.json"
original = aux.objective


def objective(j, s, y, phase):
    base = original(j, s, y, phase)
    w = tilt.factors(s)
    direction = w[:, 1] / (w[:, 1] + w[:, 2])
    active = (phase == 1) | (phase == 2)
    cost = (direction - (phase == 1).to(s.dtype)).square()
    return base + (0.25 * 896 / 138) * active * cost


def paired(x, phase):
    first = phase[:224]
    second = phase[224:448]
    use = (first == 1) | (first == 2)
    assert use.sum() == 69 and (first[use] + second[use] == 3).all()
    gap = (x[:, :224][:, use] - x[:, 224:448][:, use]).abs().amax(-1)
    assert gap.shape == (8, 69) and gap.isfinite().all()
    return gap.numpy()


def prepare(path):
    rows, y = mem.inputs()
    phase, _ = aux.targets(y)
    assert mem.data.seal.sha(mem.PATH) == aux.exp.LOCK
    with np.load(mem.PATH, allow_pickle=False) as bank:
        train = rows["train"]
        _, after, _ = aux.learn.inputs(
            train, train, y, bank["trainIndex"], bank["trainDistance"]
        )
    gap = paired(after, phase)
    print("identical pairs", (gap == 0).sum(1), flush=True)
    with patch.object(aux, "objective", objective):
        doc, times = aux.prepare(path)
    doc["pairedMaxGap"] = gap
    return doc, times


if __name__ == "__main__":
    torch.set_num_threads(4)
    doc, times = prepare(Path(sys.argv[1]))
    mem.head.io.save(doc, times, PATH, TIMES, 1846)
