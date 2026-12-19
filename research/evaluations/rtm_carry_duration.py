"""R1578. Limit recovery to the first request after re-entry."""

import numpy as np
import rtm_carry_calibration as trial
import torch

b, root, raw = trial.b, trial.root, trial.raw
PATH = root / "rtm-autoresearch-1578-duration.json.gz"


def decisions(use):
    events = trial.prior.starts(use)
    initial, resume = events["initial"], events["resume"]
    delay = np.zeros_like(use)
    delay[..., 1:] = resume[..., :-1]
    return {
        "once": resume,
        "initial": initial,
        "entry": initial | resume,
        "delay": delay,
        "twice": resume | (delay & use),
        "neverAgain": use & ~np.maximum.accumulate(resume, axis=-1),
    }


def prepare():
    models = {}
    for m, (ratio, short, full) in trial.evidence().items():
        values = {}
        for k, flag in decisions(ratio > raw.TOL).items():
            values[k] = {
                "counts": flag.sum(-1).tolist(),
                "p": np.where(flag, full, short).tolist(),
            }
        models[m] = values
    return {"run": 1578, "parent": trial.prior.LOCK, "models": models}


if __name__ == "__main__":
    torch.set_num_threads(1)
    assert not PATH.exists()
    doc = prepare()
    b.fresh.write(PATH, doc)
    assert b.fresh.read(PATH) == doc
    print(raw.prior.digest(doc))
    for m, d in doc["models"].items():
        print(m, {k: int(np.sum(v["counts"])) for k, v in d.items()})
