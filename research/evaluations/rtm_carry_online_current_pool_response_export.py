"""R2869. Export only paired features with verified delivery errors and two writes."""

import hashlib
from pathlib import Path

import numpy as np

ROOT = Path("research/results")
PATH = ROOT / "rtm-autoresearch-2869-transfer-input.npz"
READ = ROOT / "rtm-autoresearch-2848-response-read.npz"
FIT = ROOT / "rtm-autoresearch-2830-response-write.npz"
SOURCE = "204fe67ee3e342e207e5478e9f67d6e3964136c38ad358a9e108cab98237e7f9"
TRAIN = "0ddd55ed541f040e59e74e68116e893a9f8eea02da88f1e689b3b6a2b89d1ece"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def prepare():
    assert sha(FIT) == TRAIN and sha(READ) == SOURCE
    with np.load(READ) as r, np.load(FIT) as f:
        u = r["inputs"]
        assert np.isin(u[:, 1, 3], [0, 1]).all()
        x = u[u[:, 1, 3] == 1]
        assert x.shape == (19905, 2, 8) and np.isfinite(x).all()
        return {
            "x": x,
            "w": f["internal"],
            "source": np.array(SOURCE),
            "train": np.array(TRAIN),
        }


if __name__ == "__main__":
    with PATH.open("xb") as file:
        np.savez_compressed(file, **prepare())
    print(sha(PATH))
