"""R1825. Require every stored slot to vanish at the masked outcome."""

import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import rtm_trust_analog_fit as train
import torch

exp, mem = train.exp, train.mem
PATH = mem.data.root / "rtm-autoresearch-1825-residual.npz"
TIMES = mem.data.root / "rtm-autoresearch-1825-times.json"
BASE = exp.assemble


def assemble(pair, bank, index, dist, kind):
    before = BASE(pair, bank, index, dist, kind)
    raw = before[:, :56].reshape(-1, 7, 8)
    r = raw[..., 2]
    v = raw * r.unsqueeze(-1)
    v[..., 0] = raw[..., 0] - torch.from_numpy(bank[2][index, 0])
    v[..., 2] = r
    v[..., 7] = r * r.abs()
    if kind == "masked":
        assert torch.count_nonzero(v) == 0
    assert torch.isfinite(v).all()
    return torch.cat([v.flatten(1), before[:, 56:]], 1)


def prepare(path):
    assert mem.data.seal.sha(mem.PATH) == exp.LOCK
    with (
        np.load(mem.PATH, allow_pickle=False) as f,
        patch.object(exp, "assemble", assemble),
    ):
        doc, times = train.prepare(path, f)
        for key in mem.study.KEYS:
            for k in ("masked", "no_episode", "no_relation"):
                j = exp.NAMES.index(k)
                assert np.abs(doc[key + "Score"][j]).max() <= 1e-10
                np.testing.assert_allclose(
                    doc[key][:, j],
                    f[key][:, mem.NAMES.index("weight")],
                    atol=1e-10,
                    rtol=0,
                )
    return doc, times


if __name__ == "__main__":
    torch.set_num_threads(4)
    doc, times = prepare(Path(sys.argv[1]))
    mem.head.io.save(doc, times, PATH, TIMES, 1825)
