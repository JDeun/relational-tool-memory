"""R1683. Save the six post-hoc C projections before conditional training is scored."""

import numpy as np
import rtm_trust_cause_transfer as trial
import torch

PATH = trial.timing.root / "rtm-autoresearch-1683-post.npz"


def prepare():
    assert trial.timing.sha(trial.fit.PATH) == trial.archive.LOCK
    with np.load(trial.fit.PATH, allow_pickle=False) as f:
        z = f["joint"]
        assert tuple(f["names"]) == trial.fit.ARMS
    post = [trial.cause_only(z[-1], z[trial.fit.ARMS.index(k)]) for k in trial.KINDS]
    return {
        "names": np.array(trial.KINDS),
        "weights": np.array(trial.archive.LOCK),
        "joint": np.stack(post),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    doc = prepare()
    if not PATH.exists():
        with PATH.open("xb") as f:
            np.savez_compressed(f, **doc)
    with np.load(PATH, allow_pickle=False) as f:
        for k, v in doc.items():
            np.testing.assert_array_equal(v, f[k])
    print(trial.timing.sha(PATH))
