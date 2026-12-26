"""R2159. Freeze conditional predictions before accessing evaluation targets."""

import sys

import numpy as np
import rtm_carry_online_current_conditional_fit as fit
import torch

trial = fit.reward.trial
run = trial.run
model = trial.model
NAMES = (*run.NAMES, "previous")
PATH = fit.PATH.with_name("rtm-autoresearch-2159-conditional-forecast.npz")
REFERENCE = "513532d7169e4c53bee989356b930836872532a2317de89e66f4e25dedface46"


def decisions(lock):
    selected, logits = run.validate(lock, **fit.OPTIONS)
    previous = trial.decisions()
    run.data.trial.select.validate_policy(
        selected, logits, previous["flips"], run.fit.NAMES
    )
    old = previous["choices"]
    np.testing.assert_array_equal(selected[-1], old[4])
    choices = np.concatenate([selected, old[5:], old[:1]])
    steps = previous["steps"]
    start = np.where(choices >= 0, steps[np.arange(len(steps))[:, None], choices], 64)
    np.testing.assert_array_equal(start[4:8], previous["start"][4:])
    np.testing.assert_array_equal(start[-1], previous["start"][0])
    return {
        "choices": choices,
        "start": start,
        "steps": steps,
        "flips": previous["flips"],
    }


def prepare(lock):
    data = decisions(lock)
    res = trial.replay(data, lock)
    assert model.sha(trial.PATH) == REFERENCE
    with np.load(trial.PATH) as old:
        ref = old["forecast"][1]
    p = res["forecast"][1]
    np.testing.assert_array_equal(p[4:8], ref[4:])
    np.testing.assert_array_equal(p[-1], ref[0])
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
