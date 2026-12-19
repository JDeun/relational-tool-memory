"""R1891. Align past and present under a simultaneous binary outcome relabeling."""

import json
import sys
from pathlib import Path

import numpy as np
import rtm_carry_probe_aligned_fit as fit
import torch

study = fit.study
LOCK = "fe9cf3b957bb3aea106ac6a9ed05145f744721e54b24d1f52b2dbb3e0aabe5be"
PATH = fit.PATH.with_name("rtm-autoresearch-1891-invariant.npz")
TIMES = PATH.with_name("rtm-autoresearch-1891-times.json")


def flip(x):
    swapped = x.clone()
    swapped[..., :6] = x[..., [1, 0, 3, 2, 5, 4]]
    swapped[..., 0, 7] = -x[..., 0, 7]
    return swapped


def canonical(x):
    assert x.shape[-2:] == (2, 8) and torch.isfinite(x).all()
    diff = x[..., 1:6:2] - x[..., 0:6:2]
    features = torch.cat([diff[..., 0, :], x[..., 0, 7:8], diff[..., 1, :]], -1)
    pivot = features.gather(-1, features.abs().argmax(-1, keepdim=True))
    return torch.where((pivot < 0).unsqueeze(-1), flip(x), x)


def checked(x):
    z = canonical(x)
    assert torch.equal(z, canonical(flip(x))) and torch.equal(z, canonical(z))
    assert torch.equal(flip(flip(x)), x) and not torch.equal(z, x)
    return z


def prepare(path):
    assert (
        study.sha(fit.PATH) == LOCK
        and study.sha(fit.data.acquire.PATH) == fit.data.LOCK
    )
    doc, times = study.prepare(
        path, training_data=(fit.data.PATH, fit.LOCK, fit.data.LOCK), transform=checked
    )
    with np.load(fit.PATH, allow_pickle=False) as old:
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
