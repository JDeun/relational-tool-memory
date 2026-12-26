"""R3239. Rebuild the older R3086 observations with the prospective pipeline."""

import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import rtm_carry_online_current_second_prospective as study
import torch


def replay(path):
    model = study.model
    old = study.old
    with np.load(old.data.PATH) as f:
        old.data.verify(f)
        d = {k: f[k] for k in f.files}
    reader = model.net.Reader(path)
    before = reader.base.net.ordinary()
    with patch.object(study.data, "panel", old.data.panel):
        out = study.predict(reader, d)
    assert torch.equal(before, reader.base.net.ordinary())
    _, _, _, stop, first, one = study.panel.inputs()
    np.testing.assert_array_equal(out["first"], first)
    np.testing.assert_array_equal(out["stop"], stop)
    np.testing.assert_array_equal(out["one"], one)
    with np.load(study.panel.PATH) as f:
        for k in ("pairs", "grid", "blind"):
            np.testing.assert_array_equal(out[k], f[k])
    scores, _, _ = study.bounded.inputs(study.gate.LOCK)
    np.testing.assert_allclose(out["scores"], scores[-1], atol=1e-10, rtol=0)
    for t in range(2):
        for i in range(0, 256, 32):
            s = slice(i, i + 32)
            oldwin, _ = study.bounded.decisions(scores[-1, :, t, s])
            newwin, _ = study.bounded.decisions(out["scores"][:, t, s])
            np.testing.assert_array_equal(newwin, oldwin)
    print("R3086 choices and all signed-panel forecasts reproduced")


if __name__ == "__main__":
    torch.set_num_threads(4)
    replay(Path(sys.argv[1]))
