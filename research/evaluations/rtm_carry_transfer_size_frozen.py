"""R2050. Apply the frozen writes on 2B and measure its own training-only surrogate."""

import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_carry_transfer_size as size
import torch

model = size.model
PATH = size.WEIGHTS.with_name("rtm-autoresearch-2050-size.npz")


@torch.no_grad()
def run(path):
    w, d = size.params()
    with np.load(model.source.PATH, allow_pickle=False) as f:
        train = torch.from_numpy(f["x"][f["slot"] != 0])
        held = torch.from_numpy(f["test_x"][f["test_slot"] != 0])
    assert train.shape == (25462, 2, 8) and held.shape[1:] == (2, 8)
    with torch.enable_grad():
        reader = size.net.Reader(path)
    ordinary = reader.base.net.ordinary()
    checks = model.prior.audit(reader, train[:: len(train) // 16][:16], w)
    results = {
        "weights": np.array(size.LOCK),
        "revision": np.array(size.REVISION),
        "source": np.array(model.LOCK),
        "checks": np.array(list(checks.values())),
        "scale": np.array(reader.scale[False]),
        "divisor": np.array(d),
    }
    for key, x, k in (
        ("teacher", train, "internal"),
        ("internal", held, "internal"),
        ("relationOff", held, "relationOff"),
    ):
        t = perf_counter()
        v = torch.cat([model.read(reader, u, k, w) for u in x.split(256)]) / d
        print(key, len(x), perf_counter() - t, flush=True)
        assert v.shape == (len(x),) and v.isfinite().all()
        if k == "relationOff":
            assert not v.any()
        results[key] = v.numpy()
    assert torch.equal(ordinary, reader.base.net.ordinary()) and ordinary.shape == (
        6,
        248320,
    )
    results["ordinary"] = np.array([6, 0])
    return results


if __name__ == "__main__":
    torch.set_num_threads(4)
    with size.active():
        result = run(Path(sys.argv[1]))
    with Path(sys.argv[2]).open("xb") as f:
        np.savez_compressed(f, **result)
