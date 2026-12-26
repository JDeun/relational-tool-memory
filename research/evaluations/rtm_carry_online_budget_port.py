"""R3526–3528. Read five frozen pairs on a single loaded backbone, without labels."""

import os
import sys
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_mmap as mapping
import rtm_carry_online_current_spread_transfer as reader
import torch

LOCK = "8fcc973b21fd8225864da72c4ccce38277362a99f61a8455cc5ba6de1d8213f0"
FILES = {
    "2B": "3526-port-2b",
    "olmo-1b": "3527-port-olmo",
    "gemma-e2b": "3528-port-gemma",
}


def run(path, name, source, dest):
    assert name in FILES and not dest.exists() and reader.model.sha(source) == LOCK
    with np.load(source) as f:
        assert set(f.files) == {"x", "w", "weights"}
        x, w, locks = f["x"], f["w"], f["weights"]
        assert x.shape == (13848, 2, 8) and w.shape == (5, 2, 8, 8)
        assert np.isfinite(x).all() and np.isfinite(w).all()
    start = perf_counter()
    assert os.environ["HF_DEACTIVATE_ASYNC_LOAD"] == "1"
    store = mapping.Backed(dest.parent)
    with patch.object(mapping.loading, "_materialize_copy", store.copy):
        loaded = reader.port.reader_for(path, name)
    if name == "gemma-e2b":
        assert store.bytes > 10_000_000_000
    ordinary = loaded[0]
    before = ordinary().clone()
    assert len(before) == 6 and before.isfinite().all()
    init = perf_counter() - start
    print("loaded", name, store.bytes, init, flush=True)
    # Reuse only the loaded functions. Keep all per-seed checks, including
    # an actual ordinary evaluation on each side of each transfer.
    with patch.object(reader.port, "reader_for", return_value=loaded):
        records = [reader.transfer(path, name, x, a) for a in w]
    assert torch.equal(before, ordinary())
    data = {
        "input": np.array(LOCK),
        "weights": locks,
        "init": np.array(init),
        "mapped": np.array(store.bytes),
        "wall": np.array(perf_counter() - start),
    }
    for key in records[0]:
        v = np.stack([r[key] for r in records])
        if key in (
            "backbone",
            "revision",
            "unique",
            "names",
            "scale",
            "mixed",
            "ordinary",
        ):
            assert (v == v[0]).all()
            v = v[0]
        data[key] = v
    assert data["scores"].shape == (5, 3, len(x), 4)
    reader.model.save(dest, data)


if __name__ == "__main__":
    torch.set_num_threads(4)
    if sys.argv[1:] == ["--probe"]:
        mapping.test()
        print("reader ready", torch.__version__)
    else:
        path, name, source, dest = sys.argv[1:]
        run(Path(path), name, Path(source), Path(dest))
