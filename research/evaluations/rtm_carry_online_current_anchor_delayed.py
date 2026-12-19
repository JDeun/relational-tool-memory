"""R2162. Check the null policy against the previous error-only policy."""

import sys

import numpy as np
import rtm_carry_online_current_anchor_fit as fit
import rtm_carry_online_current_conditional_delayed as old
import torch

trial = old.trial
model = old.model
NAMES = fit.run.fit.NAMES
REFERENCE = "86c1d5432c4f637b4b7d39ba19df3d77f746cff8c88b5aa8b076e4dace9e6621"
PATH = fit.PATH.with_name("rtm-autoresearch-2162-anchor-forecast.npz")


def decisions(lock):
    selected, logits = fit.run.validate(lock, **fit.OPTIONS)
    assert model.sha(old.PATH) == REFERENCE
    with np.load(old.PATH) as f:
        assert tuple(f["names"]) == old.NAMES
        steps, flips = f["steps"], f["flips"]
        fit.select.validate_policy(selected, logits, flips, NAMES)
        start = np.where(
            selected >= 0, steps[np.arange(len(steps))[:, None], selected], 64
        )
        idx = old.NAMES.index("error")
        np.testing.assert_array_equal(selected[-1], f["choices"][idx])
        np.testing.assert_array_equal(start[-1], f["start"][idx])
    return {"choices": selected, "start": start, "steps": steps, "flips": flips}


def prepare(lock):
    data = decisions(lock)
    res = trial.replay(data, lock)
    p = res["forecast"][1]
    with np.load(old.PATH) as f:
        np.testing.assert_array_equal(p[-1], f["forecast"][old.NAMES.index("error")])
    return {
        **data,
        "names": np.array(NAMES),
        "source": res["source"],
        "errors": res["errors"],
        "forecast": p,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    model.save(PATH, prepare(sys.argv[1]))
