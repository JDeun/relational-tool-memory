"""R1136. Freeze routing rules requiring one or both signs to support withdrawal."""

import numpy as np
import rtm_record_withdraw_score as old
import torch

study = old.study
b, root, digest = study.b, study.root, study.digest
PATH = root / "rtm-autoresearch-1136-forecasts.json.gz"


def combine(a, c):
    assert a.shape == c.shape and np.all((a == 0) | (c == 0) | (a == c))
    assert np.min([a, c]) >= 0 and np.max([a, c]) <= 1
    return {"both": np.minimum(a, c), "either": np.maximum(a, c), "mean": (a + c) / 2}


def prepare():
    prior = b.fresh.read(study.PATH)
    assert digest(prior) == old.LOCK and prior == study.prepare()
    outputs = {}
    for m, arms in prior["outputs"].items():
        z = {}
        for k in ("internal", "linear", "bilinear", "reverse"):
            a, c = (np.asarray(arms[k + "_" + mode]) for mode in ("toward", "filter"))
            for name, x in combine(a, c).items():
                z[k + "_" + name] = x.tolist()
        assert len(z) == 12 and not z.keys() & arms.keys()
        outputs[m] = z
    return {"run": 1136, "prior": old.LOCK, "outputs": outputs}


if __name__ == "__main__":
    torch.set_num_threads(1)
    assert not PATH.exists()
    doc = prepare()
    b.fresh.write(PATH, doc)
    print(digest(doc))
