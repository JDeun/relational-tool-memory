"""R5454–5457. Forecast with both duration priors before target acquisition."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_confirmation_value as value
import rtm_carry_online_budget_duration as original


def path(i):
    return value.ROOT / f"rtm-autoresearch-{5454 + i}-confirmation-duration.npz"


def verify(i):
    with np.load(path(i)) as f:
        assert str(f["registration"]) == value.REG and int(f["run"]) == 5454 + i
        assert str(f["inputs"]) == value.pred.sha(value.pred.inputs.path(i))
        assert str(f["reader"]) == value.pred.sha(value.pred.output(i))
        assert f["error"] < 1e-10 and max(f["prefix"]) < 1e-10
        predictions = f["values"]
    with np.load(value.pred.inputs.path(i)) as d, np.load(value.pred.output(i)) as doc:
        live = np.arange(64) >= (d["steps"][:, 5] + 2)[:, None, None]
        assert (
            predictions.shape == (2, 2, 2, 256, 9, 64)
            and np.isfinite(predictions).all()
        )
        assert predictions.min() >= 0 and predictions.max() <= 1 + 1e-12
        assert not np.where(live, 0, predictions).any()
        for ref, expected in zip(
            predictions[0], (doc["one"], doc["pairs"][..., 5, :]), strict=True
        ):
            np.testing.assert_allclose(
                ref, np.where(live, expected, 0), atol=1e-10, rtol=0
            )
    return predictions


def capture(i):
    dest = path(i)
    assert not dest.exists()
    with TemporaryDirectory() as temp, patch.object(original, "old", value):
        work = Path(temp)
        original.capture(i, work)
        with np.load(original.path(i, work)) as z:
            saved = dict(z)
        saved.update(run=5454 + i, registration=value.REG)
        with dest.open("xb") as f:
            np.savez_compressed(f, **saved)
    verify(i)
    print(i, dest.name, value.pred.sha(dest), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("panel", type=int, choices=range(4))
    if not __debug__:
        p.error("Assertions required")
    original.torch.set_num_threads(1)
    capture(p.parse_args().panel)
