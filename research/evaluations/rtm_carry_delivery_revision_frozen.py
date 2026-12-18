"""R1987. Bind local and linked revision forecasts before the independent outcomes."""

import hashlib

import numpy as np
import rtm_carry_delivery_duration_features as source
import rtm_carry_delivery_propagation as study
import torch

LOCK = "283aa537c5e763b3f2f671f4ffe629bf3c2d3bdcf6daccd8dd544a84f03a2da5"
PATH = source.PATH.with_name("rtm-autoresearch-1987-revision.npz")
run = study.run


def prepare():
    assert source.sha(source.PATH) == LOCK
    with np.load(source.PATH, allow_pickle=False) as f:
        doc = {k: f[k] for k in f.files}
    base, p = source.replay(doc)
    joint, local = study.channels(run.priors()[-1])
    marginal = run.priors()[[3, 4]] @ run.MASKS
    np.testing.assert_allclose(marginal, 0.2, rtol=0, atol=1e-14)
    solo = run.integrate(doc["values"], base["steps"], local.reshape(-1, 256)).reshape(
        p.shape
    )
    ranks = doc["decisions"]
    digest = hashlib.sha256()
    for i in range(len(ranks)):
        pred, flag = study.forecasts(base, p, solo, i, ranks)
        assert pred.shape == (3, 256, 64) and 0 <= pred.min() <= pred.max() <= 1
        digest.update(pred.astype("<f8", copy=False).tobytes())
        digest.update(flag.astype("u1", copy=False).tobytes())
    record = {
        "source": np.array(LOCK),
        "forecasts": np.array(digest.hexdigest()),
        "decisions": ranks[:, :, 0],
        "marginal": marginal,
        "joint": joint @ run.MASKS,
        "local": local @ run.MASKS,
    }
    return record, base, p, solo, ranks


def verify(doc):
    with np.load(PATH, allow_pickle=False) as f:
        assert set(f.files) == set(doc)
        for k, v in doc.items():
            np.testing.assert_array_equal(f[k], v)


if __name__ == "__main__":
    torch.set_num_threads(1)
    doc, *_ = prepare()
    if not PATH.exists():
        with PATH.open("xb") as f:
            np.savez_compressed(f, **doc)
    verify(doc)
    print(source.sha(PATH), doc["forecasts"])
