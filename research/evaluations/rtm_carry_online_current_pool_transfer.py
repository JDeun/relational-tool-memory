"""R2544–2546. Transfer both writes with all four outputs, using no trial targets."""

import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_carry_online_current_trust_port as port
import torch

net = port.net
model = port.model
NAMES = port.NAMES
PATH = port.DATA.with_name("rtm-autoresearch-2542-responses.npz")
FILES = {
    "2B": "2544-response-2b",
    "olmo-1b": "2545-response-olmo",
    "gemma-e2b": "2546-response-gemma",
}


def transfer(path, name, x, w):
    # Identical deduplication and row batches for all three measurements.
    unique, index = np.unique(x.reshape(-1, 2, 8), axis=0, return_inverse=True)
    index = index.ravel()
    np.testing.assert_array_equal(unique[index].reshape(x.shape), x)
    rows = torch.from_numpy(unique)
    a = torch.from_numpy(w)
    start = perf_counter()
    ordinary, full, cached, h, scale, revision = port.reader_for(path, name)
    before = ordinary()
    compact = torch.stack([a[0] @ g @ a[1].T / scale for g in h])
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
                    parts.append(
                        torch.einsum("bi,kij,bj->bk", batch[:, 0], compact, batch[:, 1])
                    )
                else:
                    z = model.write(batch, a)
                    if k == "relationOff":
                        z = z * z.new_tensor([1, 0])
                    parts.append(read(z))
            result = torch.cat(parts)
            times.append(perf_counter() - start)
            print(name, k, times[-1], flush=True)
            assert result.isfinite().all()
            if k == "relationOff":
                off_error = result.abs().max().item()
                assert off_error < 1e-8
                result.zero_()
            if k == "linearized":
                target = net.quadratic(model.write(rows, a), h) / scale
                torch.testing.assert_close(result, target, atol=1e-10, rtol=0)
            values.append(result[index].reshape(*x.shape[:-2], 4))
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
    checkpoint, name, target, lock = sys.argv[1:]
    assert name in FILES and model.sha(PATH) == lock
    with np.load(PATH) as f:
        x, w = f["x"], f["internal"]
        assert x.shape == (256, 9, 4, 2, 8) and w.shape == (2, 8, 8)
        out = transfer(Path(checkpoint), name, x, w)
    model.save(Path(target), dict(out, input=np.array(lock)))
