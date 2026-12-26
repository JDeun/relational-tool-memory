"""R2312–2316. Write only the change since the immediately preceding relation."""

import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import rtm_carry_online_current_alarm_port as port
import torch

source = port.source
model = source.model
PATH = source.INPUT.with_name("rtm-autoresearch-2312-change-inputs.npz")


def transform(x):
    if x.shape[-2:] != (2, 8) or not np.isfinite(x).all():
        raise ValueError("expected finite experience and relation vectors")
    result = x.copy()
    result[..., 1:, 1, :] -= x[..., :-1, 1, :]
    return result


def export():
    assert model.sha(source.INPUT) == source.SOURCE
    with np.load(source.INPUT) as f:
        x = f["x"]
        parent = f["source"]
    y = transform(x)
    np.testing.assert_array_equal(y[..., 0, :], x[..., 0, :])
    np.testing.assert_array_equal(y[..., 0, :, :], x[..., 0, :, :])
    np.testing.assert_allclose(
        y[..., 1, :].cumsum(-2), x[..., 1, :], atol=1e-14, rtol=0
    )
    for j in range(1, 4):
        np.testing.assert_array_equal(y[..., :j, :, :], transform(x[..., :j, :, :]))
    repeated = np.repeat(x[..., :1, :, :], 3, axis=-3)
    assert not transform(repeated)[..., 1:, 1, :].any()
    return {"x": y, "source": parent, "original": np.array(source.SOURCE)}


def prepare(path, name, lock):
    assert model.sha(PATH) == lock
    with np.load(PATH) as f:
        for k, v in export().items():
            np.testing.assert_array_equal(v, f[k])
    fn = port.prepare if name in port.MODELS else source.prepare
    with patch.object(source, "SOURCE", lock), patch.object(source, "INPUT", PATH):
        out = fn(path, name)
    return out


if __name__ == "__main__":
    torch.set_num_threads(4)
    if len(sys.argv) == 1:
        model.save(PATH, export())
    else:
        model.save(
            Path(sys.argv[3]), prepare(Path(sys.argv[1]), sys.argv[2], sys.argv[4])
        )
