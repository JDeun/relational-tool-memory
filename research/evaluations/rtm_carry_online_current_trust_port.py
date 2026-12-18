"""R2419–2422. Transfer frozen post-verification writes without retraining."""

import sys
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import rtm_carry_online_current_alarm_port as port
import torch

source = port.source
model = source.model
net = port.net
size = source.size
DATA = source.INPUT.with_name("rtm-autoresearch-2412-trust.npz")
WEIGHTS = source.INPUT.with_name("rtm-autoresearch-2415-trust.npz")
INPUT = "81123ce1a680121c7e26a32f890744a5281becc10dfc07ed66eca166fcbd6d9a"
LOCK = "5d43451a5057dcb6f8a720e02ff8d71f7bf83142f9f99b37c948eef98f375687"
NAMES = ("internal", "relationOff", "linearized")
OUTPUTS = {
    "2B": "2420-trust-2b",
    "olmo-1b": "2421-trust-olmo",
    "gemma-e2b": "2422-trust-gemma",
}


def parameters():
    assert model.sha(DATA) == INPUT and model.sha(WEIGHTS) == LOCK
    with np.load(DATA) as f, np.load(WEIGHTS) as g:
        assert str(g["source"]) == INPUT
        x, w = f["test_x"], g["internal"]
        assert x.shape == (384, 9, 4, 2, 8) and w.shape == (2, 8, 8)
        assert np.isfinite(x).all() and np.isfinite(w).all()
    return x, w


def reader_for(path, name):
    if name == "2B":
        with (
            patch.object(size.cp, "FILES", size.FILES),
            patch.object(size.qwen, "Frozen", size.Larger),
        ):
            reader = net.Reader(path)
        return (
            reader.base.net.ordinary,
            reader.full,
            reader.logits,
            reader.h[False],
            reader.scale[False],
            size.REVISION,
        )
    reader = port.Reader(path, name)
    return (
        reader.ordinary,
        reader.full,
        reader.cached,
        reader.h,
        reader.scale,
        port.MODELS[name][0],
    )


def transfer(path, name, x, w):
    # Identical deduplication and row batches for all three measurements.
    unique, index = np.unique(x.reshape(-1, 2, 8), axis=0, return_inverse=True)
    index = index.ravel()
    np.testing.assert_array_equal(unique[index].reshape(x.shape), x)
    rows = torch.from_numpy(unique)
    a = torch.from_numpy(w)
    start = perf_counter()
    ordinary, full, cached, h, scale, revision = reader_for(path, name)
    before = ordinary()
    compact = source.matrix(a, h, scale)
    print(name, len(rows), scale, flush=True)
    with torch.no_grad():

        def read(z):
            return net.joint(cached(net.corners(z))) / scale

        probe = model.write(rows[torch.linspace(0, len(rows) - 1, 8).long()], a)
        raw = full(net.corners(probe))
        ref = read(probe)
        checks = [
            (raw - cached(net.corners(probe))).abs().max(),
            (net.joint(raw) / scale - ref).abs().max(),
        ]
        checks.extend(
            read(probe * probe.new_tensor(mask)).abs().max()
            for mask in ([1, 0], [0, 1], [0, 0])
        )
        checks.append((read(probe) - ref).abs().max())
        checks = torch.stack(checks)
        assert checks.max() < 1e-8
        setup = perf_counter() - start
        values = []
        times = []
        for k in NAMES:
            start = perf_counter()
            parts = []
            for batch in rows.split(128):
                if k == "linearized":
                    parts.append(source.contract(batch, compact))
                else:
                    z = model.write(batch, a)
                    if k == "relationOff":
                        z = z * z.new_tensor([1, 0])
                    parts.append(read(z)[:, 3])
            result = torch.cat(parts)
            times.append(perf_counter() - start)
            print(name, k, times[-1], flush=True)
            assert result.isfinite().all()
            if k == "relationOff":
                off_error = result.abs().max().item()
                assert off_error < 1e-8
                result.zero_()
            if k == "linearized":
                target = net.quadratic(model.write(rows, a), h)[:, 3] / scale
                torch.testing.assert_close(result, target, atol=1e-10, rtol=0)
            values.append(result[index].reshape(x.shape[:-2]))
        assert (
            before.shape[0] == 6
            and before.isfinite().all()
            and torch.equal(before, ordinary())
        )
    return {
        "backbone": np.array(name),
        "revision": np.array(revision),
        "unique": np.array(len(rows)),
        "off_error": np.array(off_error),
        "names": np.array(NAMES),
        "checks": checks.numpy(),
        "scale": np.array(scale),
        "mixed": h.numpy(),
        "compact": compact.numpy(),
        "ordinary": np.array([6, 0]),
        "scores": torch.stack(values).numpy(),
        "setup": np.array(setup),
        "seconds": np.array(times),
    }


if __name__ == "__main__":
    torch.set_num_threads(4)
    name = sys.argv[2]
    assert name in OUTPUTS
    result = transfer(Path(sys.argv[1]), name, *parameters())
    model.save(
        Path(sys.argv[3]), dict(result, input=np.array(INPUT), weights=np.array(LOCK))
    )
