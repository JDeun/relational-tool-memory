"""R1893. Train using outcome sensitivity to cause reweighting, computed without labels."""

import json
import sys
from pathlib import Path

import numpy as np
import rtm_carry_probe_invariant as previous
import torch
from rtm_carry_probe_temporal_bound import interval

study = previous.study
fit = previous.fit
LOCK = "e601498eaa44c3e10d50805485ea3aad407d88f29dc42a3704161875fc56c119"
PATH = previous.PATH.with_name("rtm-autoresearch-1893-impact.npz")
TIMES = PATH.with_name("rtm-autoresearch-1893-times.json")


def weights(b):
    assert b.ndim == 4 and b.shape[0] == 2 and b.shape[-2:] == (3, 2)
    assert torch.isfinite(b).all() and b.min() >= -1e-12
    lo, hi = interval(b.numpy(), (0, 1, 2))
    raw = 1 + 3 * np.minimum(1, (hi - lo) / 0.1)
    assert np.all((raw >= 1) & (raw <= 4))
    return torch.from_numpy(raw / raw.mean(axis=1, keepdims=True))


def prepare(path):
    assert (
        study.sha(previous.PATH) == LOCK
        and study.sha(fit.data.acquire.PATH) == fit.data.LOCK
    )
    doc, times = study.prepare(
        path,
        training_data=(fit.data.PATH, fit.LOCK, fit.data.LOCK),
        transform=previous.checked,
        weight_fn=weights,
    )
    with np.load(previous.PATH, allow_pickle=False) as old:
        for k in (
            "held",
            "names",
            "lag",
            "ordinary",
            "checkNames",
            "schedule",
            "source",
        ):
            np.testing.assert_array_equal(doc[k], old[k])
        assert np.all(np.any(doc["weights"] != old["weights"], axis=(1, 2, 3)))
    doc["prior"] = np.array(LOCK)
    return doc, times


if __name__ == "__main__":
    torch.set_num_threads(4)
    doc, times = prepare(Path(sys.argv[1]))
    if not PATH.exists():
        with PATH.open("xb") as f:
            np.savez_compressed(f, **doc)
        with TIMES.open("x") as f:
            json.dump(times, f, sort_keys=True, allow_nan=False)
    with np.load(PATH, allow_pickle=False) as f:
        for k, v in doc.items():
            np.testing.assert_array_equal(f[k], v)
    print(study.sha(PATH), doc["checks"])
