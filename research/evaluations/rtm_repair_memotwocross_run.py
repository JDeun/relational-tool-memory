"""R8429/30. Live internal and external writes for each distinct route input."""

import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_failure_log_read as checkpoint
import rtm_repair_memodaypair_data as prior
import rtm_repair_memotwocross_data as src
import torch
from rtm_repair_memodaypair_run import REVISIONS
from rtm_repair_memomatrix_tail import MultiTail, days_ids
from rtm_repair_memotwofetch_run import capture


def select(d, j):
    name = src.MODELS[j]
    keys, index, representative = src.compress(d["access"][j])
    inactive = np.flatnonzero(index[0, :, 0] < 0)
    active = keys[:, 1]
    rows = np.arange(len(keys))
    original = np.r_[active, inactive]
    data = {
        "rows": rows,
        "tokens": d[name + "Tokens"][original],
        "top": d[name + "Top"][original],
        "item": d["item"][active],
        "korean": d["korean"][active],
    }
    for k in ("a", "h", "probes", "receipts"):
        full = d[k][j]
        data[k] = full[representative]
        if not np.isin(data[k], np.arange(4)).all() or (full[index < 0] != -1).any():
            raise ValueError("Unexpected record")
        np.testing.assert_array_equal(full[index >= 0], data[k][index[index >= 0]])
    return data, keys, index, inactive


@torch.no_grad()
def run(name, path, root, out, device="cuda"):
    start = perf_counter()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    j = src.MODELS.index(name)
    n = 8429 + j
    dest = out / src.file(n, name).name
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    d, keys, index, inactive = select(
        src.io.load(root / src.file(8428, "data").name, src.PINS[8428]), j
    )
    archive = src.io.load(root / prior.file(8384 + j, name).name, src.PINS[8384 + j])
    net, tok, rev, mapped = checkpoint.reader(name, path, out)
    if (
        net.training
        or any(t.requires_grad for t in net.parameters())
        or rev != REVISIONS[j]
    ):
        raise ValueError("Unexpected checkpoint")
    net.to(device)
    ids = days_ids(tok)
    params = list(net.parameters())
    versions = [t._version for t in params]
    raw = capture(MultiTail(net, ids), tok, d, device, archive)
    raw.update(keys=keys, index=index, inactive=inactive)
    if versions != [t._version for t in params] or not all(
        np.isfinite(x).all() for x in raw.values()
    ):
        raise ValueError("Changed backbone or nonfinite result")
    src.io.save(
        dest,
        {
            "run": n,
            "registration": src.REG,
            "sources": [src.PINS[8428], src.PINS[8384 + j]],
            "name": name,
            "device": device,
            "hardware": torch.cuda.get_device_name() if device == "cuda" else "CPU",
            "revision": rev,
            "mapped": mapped,
            "torch": str(torch.__version__),
            "seconds": perf_counter() - start,
            "ids": ids,
            "layout": "Unique (history, request, physical account) rows with inverse index: full internal, full external, learned direct, native, short internal. Live passes for both edits. Inactive rows: token maxima before retrieval and on bypass, full vocabulary drift from repeated original. Timing in seconds for bypass, collection and three readers.",
        },
        raw,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(s) for s in sys.argv[2:5]), *sys.argv[5:])
