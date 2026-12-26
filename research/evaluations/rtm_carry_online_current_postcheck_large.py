"""R2196. Read R2193 writes unchanged on the verified Qwen3.5-2B-Base."""

import sys
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import rtm_carry_online_large as old
import torch

size = old.size
model = old.model
INPUT = "6c4420997a313e229b58b5f3ac0106350ea53df6665ec9bc0f47af2104cbd005"
LOCK = "ba3bb3c5ea6890b62c6964a32d4867d5495d6f35c623bb66b35bfd98c44c3a56"
NAMES = ("internal", "relationOff", "rotate")


def prepare(path):
    source = old.PATH.with_name("rtm-autoresearch-2192-postcheck.npz")
    weight = old.PATH.with_name("rtm-autoresearch-2193-postcheck-weights.npz")
    assert model.sha(source) == INPUT and model.sha(weight) == LOCK
    with np.load(weight) as f, np.load(source) as g:
        assert str(f["source"]) == INPUT and str(f["prompt"]) == model.net.base.PROMPT
        np.testing.assert_array_equal(f["ids"], model.net.base.IDS)
        a = torch.from_numpy(f["internal"])
        mask = g["test_use"]
        rows = torch.from_numpy(g["test_x"][mask])
    assert rows.shape == (31514, 2, 8)
    with (
        patch.object(size.cp, "FILES", size.FILES),
        patch.object(size.qwen, "Frozen", size.Larger),
    ):
        reader = model.net.Reader(path)
    before = reader.base.net.ordinary()
    probe = rows[torch.linspace(0, len(rows) - 1, 16).long()]
    checks = model.audit(reader, probe, a)
    scores = np.zeros((3, *mask.shape))
    seconds = []
    with torch.no_grad():
        for j, k in enumerate(NAMES):
            start = perf_counter()
            scores[j][mask] = torch.cat(
                [model.read(reader, b, a, k) for b in rows.split(256)]
            ).numpy()
            seconds.append(perf_counter() - start)
            print(k, seconds[-1], flush=True)
    assert abs(scores[1]).max() < 1e-10 and np.isfinite(scores).all()
    scores[1].fill(0)
    assert before.shape == (6, 248320) and torch.equal(
        before, reader.base.net.ordinary()
    )
    return {
        "source": np.array(INPUT),
        "weights": np.array(LOCK),
        "names": np.array(NAMES),
        "checks": checks,
        "revision": np.array(size.REVISION),
        "scale": np.array(reader.scale[False]),
        "ordinary": np.array([6, 0]),
        "scores": scores,
        "seconds": np.array(seconds),
    }


if __name__ == "__main__":
    torch.set_num_threads(4)
    model.save(Path(sys.argv[2]), prepare(Path(sys.argv[1])))
