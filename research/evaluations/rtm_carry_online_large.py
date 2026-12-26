"""R2092. Transfer recovery writes unmodified to the 2B checkpoint."""

import sys
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import rtm_carry_online_adapter as model
import rtm_carry_transfer_size as size
import torch

INPUT = "c64886fd320d1a567aa39e1063958a42f500dd70d5402f29f3a98d460298e35f"
WEIGHTS = "9032adeb0efc8fcbc4bf161b15bcb0519b5f98bf6cfae6045700b63d29e754ce"
BASE = "734f9d869a305fc647449e32820080986e7c9ce4285bc0169682d30940cb7d03"
PATH = model.PATH.with_name("rtm-autoresearch-2092-recovery-large.npz")
KINDS = ("internal", "mixed", "permuted", "relationOff")


def prepare(path):
    assert model.sha(model.WEIGHTS) == WEIGHTS
    with np.load(model.WEIGHTS) as f:
        assert str(f["source"]) == INPUT and str(f["prompt"]) == model.net.base.PROMPT
        np.testing.assert_array_equal(f["ids"], model.net.base.IDS)
        params = {k: torch.from_numpy(f[k]) for k in model.FIT}
    _, (x, *_) = model.load(INPUT)
    rows = x.reshape(-1, 2, 8)
    assert rows.shape == (27648, 2, 8)
    # Keep the restored-state prompt. Only change the backbone and checkpoint checks.
    with (
        patch.object(size.cp, "FILES", size.FILES),
        patch.object(size.qwen, "Frozen", size.Larger),
    ):
        reader = model.net.Reader(path)
    before = reader.base.net.ordinary()
    audit = model.audit(reader, rows[:: len(rows) // 16][:16], params["internal"])
    scores = []
    seconds = []
    with torch.no_grad():
        for k in KINDS:
            start = perf_counter()
            w = params["internal" if k == "relationOff" else k]
            s = torch.cat([model.read(reader, v, w, k) for v in rows.split(256)])
            assert s.isfinite().all()
            scores.append(s.reshape(384, 9, 8).numpy())
            seconds.append(perf_counter() - start)
            print(k, len(s), seconds[-1], flush=True)
    assert abs(scores[-1]).max() < 1e-10
    after = reader.base.net.ordinary()
    assert before.shape == (6, 248320) and torch.equal(before, after)
    return {
        "weights": np.array(WEIGHTS),
        "source": np.array(INPUT),
        "revision": np.array(size.REVISION),
        "scale": np.array([reader.scale[k] for k in (False, True)]),
        "names": np.array(KINDS),
        "scores": np.stack(scores),
        "checks": audit,
        "ordinary": np.array([6, 0]),
        "seconds": np.array(seconds),
    }


if __name__ == "__main__":
    torch.set_num_threads(4)
    doc = prepare(Path(sys.argv[1]))
    out = Path(sys.argv[2])
    with out.open("xb") as f:
        np.savez_compressed(f, **doc)
    print(out.name, model.sha(out), flush=True)
