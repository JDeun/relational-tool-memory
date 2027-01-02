"""R2296–2297. Read the same alarms on both sizes and contract mixed derivatives."""

import sys
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import rtm_carry_online_large as old
import torch

model = old.model
size = old.size
INPUT = old.PATH.with_name("rtm-autoresearch-2295-deadline-inputs.npz")
WEIGHTS = old.PATH.with_name("rtm-autoresearch-2289-deadline-weights.npz")
SOURCE = "4cdff3c66d3e28a0c7cc1f4b13ff3e3d7c2c61b3565dc428dc5eb42ae0a33846"
LOCK = "f432ba08b3b665eb3b3510c2957ba470e8a3f16b6628de0c7a941ad8de2c97a2"
NAMES = ("internal", "relationOff", "rotate", "mixed")


def matrix(w, h, scale):
    return w[0] @ h[3] @ w[1].T / scale


def contract(x, b):
    return ((x[:, 0] @ b) * x[:, 1]).sum(-1)


def prepare(path, backbone):
    assert backbone in ("0.8B", "2B")
    assert model.sha(INPUT) == SOURCE and model.sha(WEIGHTS) == LOCK
    with np.load(INPUT) as f, np.load(WEIGHTS) as w:
        assert str(f["source"]) == str(w["source"])
        assert str(w["prompt"]) == model.net.base.PROMPT
        np.testing.assert_array_equal(w["ids"], model.net.base.IDS)
        x = torch.from_numpy(f["x"].reshape(-1, 2, 8))
        a = torch.from_numpy(w["internal"])
        original = float(w["scale"])
    assert x.shape == (10368, 2, 8)
    start = perf_counter()
    with ExitStack() as ctx:
        if backbone == "2B":
            ctx.enter_context(patch.object(size.cp, "FILES", size.FILES))
            ctx.enter_context(patch.object(size.qwen, "Frozen", size.Larger))
        reader = model.net.Reader(path)
    scale = reader.scale[False]
    if backbone == "0.8B":
        assert scale == original
    before = reader.base.net.ordinary()
    probe = x[torch.linspace(0, len(x) - 1, 16).long()]
    checks = model.audit(reader, probe, a)
    h = reader.h[False]
    compact = matrix(a, h, scale)
    setup = perf_counter() - start
    times = []
    values = []
    with torch.no_grad():
        for k in NAMES:
            start = perf_counter()
            s = torch.cat([model.read(reader, v, a, k) for v in x.split(256)])
            times.append(perf_counter() - start)
            assert s.isfinite().all()
            values.append(s)
            print(backbone, k, times[-1], flush=True)
        start = perf_counter()
        fast = torch.cat([contract(v, compact) for v in x.split(256)])
        times.append(perf_counter() - start)
        torch.testing.assert_close(fast, values[-1], atol=1e-10, rtol=0)
        assert float(values[1].abs().max()) < 1e-10
        values[1].zero_()
        assert before.shape == (6, 248320) and torch.equal(
            before, reader.base.net.ordinary()
        )
    return {
        "input": np.array(SOURCE),
        "weights": np.array(LOCK),
        "backbone": np.array(backbone),
        "names": np.array(NAMES),
        "checks": checks,
        "scale": np.array(scale),
        "ordinary": np.array([6, 0]),
        "scores": torch.stack(values).reshape(4, 384, 9, 3).numpy(),
        "compact": compact.numpy(),
        "mixed": h.numpy(),
        "setup": np.array(setup),
        "seconds": np.array(times),
    }


if __name__ == "__main__":
    torch.set_num_threads(4)
    model.save(Path(sys.argv[3]), prepare(Path(sys.argv[1]), sys.argv[2]))
