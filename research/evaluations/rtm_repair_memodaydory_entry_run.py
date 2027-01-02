"""Count peak storage for all choices of remaining rows. No test labels."""

import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaydory_core as core
import rtm_repair_memodaydory_pullback_run as learn
import torch
from rtm_repair_memodaydory_entry_model import Entry
from rtm_repair_memodaydory_seam_run import PARENT
from rtm_repair_memodaydory_seam_trace import LiveStorage

REG = "798f557cbe50da07760249a1c60dd80a2e156c86"
PANEL = {"float32": 986803, "float64": 986804}
ARMS = ("direct", "signed")
PLAN = (5, 11)


def meta():
    return {
        "registration": REG,
        "parent": PARENT,
        "panel": PANEL,
        "arms": list(ARMS),
        "source_exit": list(PLAN),
        "masks": "ascending-little-endian",
        "threads": 1,
        "chunk": 2,
        "torch": str(torch.__version__),
        "numpy": np.__version__,
    }


class Observed(Entry):
    def layer(self, x, j, cond=None):
        if j != self.next_layer:
            raise ArithmeticError("Physical layer skipped or repeated")
        self.next_layer += 1
        self.rows[j] = len(x)
        return super().layer(x, j, cond)


def trace(net, example, params, signed, m):
    if type(m) is not int or not 0 <= m < 256 or type(signed) is not bool:
        raise ValueError("Expected a byte-sized row mask and a Boolean write switch")
    w, r, v = params
    bits = torch.tensor([bool(m & (1 << j)) for j in range(8)])
    record = {}
    net.next_layer = 0
    net.rows = np.zeros(52, dtype=np.int64)

    def write(j, h):
        if j != PLAN[0] or record:
            raise ValueError("Unexpected source callback")
        # Never hold the PyTorch endpoint buffer past this callback.
        arr = record["h"] = h.numpy().copy()
        amp = record["amp"] = learn.rule.amplitude(arr, w, r).copy()
        if signed:
            return torch.tensor(amp[:, None] * v, dtype=h.dtype)
        return None

    def select(j, g):
        if j != PLAN[1] or "amp" not in record or "g" in record:
            raise ValueError("Unexpected selection callback")
        record["prefix"] = np.int64(watch.peak)
        watch.mark()
        record["g"] = g.numpy().copy()
        return bits

    with LiveStorage() as watch:
        indices, end = net.cut(*example, *PLAN, write, select)
        record["suffix"] = np.int64(watch.span)
        record["peak"] = np.int64(watch.peak)
    idx = indices.numpy()
    if (
        not np.array_equal(idx, np.flatnonzero(bits.numpy()))
        or end.shape != indices.shape
    ):
        raise ArithmeticError("Reordered or missing scores")
    tail = np.zeros(8, np.float64)
    tail[idx] = end.numpy()
    record.update(keep=np.isin(np.arange(8), idx), tail=tail, calls=net.rows)
    return record


def collect(folder, training):
    if folder.exists():
        raise FileExistsError(folder)
    learn.verify(training, [PARENT])
    train = io.load(training / "learn.json", PARENT)
    folder.mkdir()
    torch.set_num_threads(1)
    out = {}
    with patch.object(core, "YN", (1, 2)):
        for name, seed in PANEL.items():
            cfg, weights, (example,) = learn.base.examples(getattr(torch, name), [seed])
            if example[0].shape != (8, 16 + 4 * (seed % 4)):
                raise ValueError("Unexpected batch size")
            t = learn.base.group(train, name)
            params = t["answer"][0], t["relation"][0], t["p0_v"][1]
            paths = []
            for arm in ARMS:
                net = Observed(cfg, weights, chunk=2)
                records = []
                for m in range(256):
                    records.append(trace(net, example, params, arm == "signed", m))
                    if (m + 1) % 64 == 0:
                        print(name, arm, m + 1, flush=True)
                paths.append(learn.base.stack(records))
            out.update({name + "_" + k: v for k, v in learn.base.stack(paths).items()})
    io.save(folder / "entry.json", meta(), out)


def audit(folder, seal):
    from rtm_repair_memodaydory_entry_bound import summarize

    path = folder / "entry.json"
    raw = io.load(path, seal)
    if json.loads(path.read_text()) != {
        **meta(),
        "raw": io.sha(path.with_suffix(".npz")),
    }:
        raise ValueError("Unexpected experiment metadata")
    return {
        "registration": REG,
        "seal": seal,
        "results": {
            name: summarize(learn.base.group(raw, name), name) for name in PANEL
        },
    }


if __name__ == "__main__":
    action, dest, arg = sys.argv[1:]
    if action == "collect":
        collect(Path(dest), Path(arg))
    elif action == "audit":
        print(json.dumps(audit(Path(dest), arg), sort_keys=True, allow_nan=False))
    else:
        raise ValueError(action)
