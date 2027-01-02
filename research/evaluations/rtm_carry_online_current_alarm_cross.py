"""R2329–2330. Complete the two-by-two training and inference design on Qwen."""

import sys
from pathlib import Path

import numpy as np
import rtm_carry_online_current_alarm_sharp as fit
import torch

model = fit.model
study = fit.old.study
PATH = fit.PATH.with_name("rtm-autoresearch-2330-cross.npz")
LOCK = "8141ba20ff583183bf6844fdc4faf75732ef46b56999fb62295a7b6069eceaef"
NAMES = ("internalInternal", "internalMixed", "mixedInternal", "mixedMixed")


def prepare(path):
    assert model.sha(study.INPUT) == study.SOURCE and model.sha(fit.PATH) == LOCK
    with np.load(study.INPUT) as f, np.load(fit.PATH) as g:
        assert str(g["input"]) == study.SOURCE and tuple(g["names"]) == fit.READ
        x = torch.from_numpy(f["x"].reshape(-1, 2, 8))
        params = {k: torch.from_numpy(g[k]) for k in ("internal", "mixed")}
        saved = dict(zip(fit.READ, g["scores"], strict=True))
        reader = model.net.Reader(path)
        np.testing.assert_array_equal(reader.h[False].numpy(), g["h"])
        assert reader.scale[False] == float(g["scale"])
    before = reader.base.net.ordinary()
    checks = []
    values = []
    with torch.no_grad():
        for w in params.values():
            checks.append(model.audit(reader, x[::648], w))
            for k in ("internal", "mixed"):
                v = torch.cat([model.read(reader, b, w, k) for b in x.split(256)])
                assert v.isfinite().all()
                values.append(v.numpy().reshape(384, 9, 3))
        off = torch.cat(
            [
                model.read(reader, b, params["mixed"], "relationOff")
                for b in x.split(256)
            ]
        )
        assert off.abs().max() < 1e-10
        assert before.shape == (6, 248320) and torch.equal(
            before, reader.base.net.ordinary()
        )
    errors = np.array(
        [
            abs(values[i] - saved[k]).max()
            for i, k in ((0, "internal"), (1, "linearized"), (3, "mixed"))
        ]
    )
    assert errors.max() < 1e-8
    return {
        "input": np.array(study.SOURCE),
        "weights": np.array(LOCK),
        "names": np.array(NAMES),
        "checks": np.stack(checks),
        "ordinary": np.array([6, 0]),
        "off": off.numpy(),
        "errors": errors,
        "scores": np.stack(values),
    }


if __name__ == "__main__":
    torch.set_num_threads(4)
    model.save(PATH, prepare(Path(sys.argv[1])))
