"""R4165-4174. Toggle rewards on inactive and active positions independently."""

import argparse
from functools import partial
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_exposure as exposure
import torch

dual = exposure.dual
REGISTER = "38fd7058810663e9f34e7c88ac3900d40219fd72"
ARMS = {"10": 4165, "01": 4170}


def output(arm, seed):
    i = ARMS[arm] + dual.train.SEEDS.index(seed)
    return exposure.cross.ROOT / f"rtm-autoresearch-{i}-factor-{arm}.npz"


def prepare(arm):
    prior, locks, features = exposure.prior.prepare()
    final, other, ex = exposure.prepare()
    assert locks == other and set(features) == set(ex)
    for k in features:
        np.testing.assert_array_equal(features[k], ex[k])
    for k in (0, 1, 3):
        assert torch.equal(prior[k], final[k])
    x, keep, old, c = prior
    new = final[2]
    inactive = c == 0
    assert (c >= 0).all() and not new[inactive].any()
    assert int((old[inactive] != 0).sum()) == 43238
    remove = torch.where(inactive, new, old)
    active = torch.where(inactive, old, new)
    assert torch.equal(remove + active, old + new)
    assert not remove[inactive].any()
    assert torch.equal(remove[~inactive], old[~inactive])
    assert torch.equal(active[~inactive], new[~inactive])
    assert torch.equal(active[inactive], old[inactive])
    coeff = {"10": remove, "01": active}[arm]
    assert not coeff[~keep].any() and int(keep.sum()) * 9 == 32742
    return (x, keep, coeff, c), locks, features


def candidate(arm):
    assert arm in ARMS
    return SimpleNamespace(
        dual=dual,
        LOCK=exposure.LOCK,
        prepare=partial(prepare, arm),
        output=partial(output, arm),
    )


if __name__ == "__main__":
    torch.set_num_threads(4)
    p = argparse.ArgumentParser()
    p.add_argument("arm", choices=ARMS)
    p.add_argument("checkpoint", nargs="?")
    a = p.parse_args()
    obj = candidate(a.arm)
    with (
        patch.object(dual, "prepare", obj.prepare),
        patch.object(dual, "loss", exposure.base.loss),
        patch.object(dual, "output", obj.output),
    ):
        dual.run(a.checkpoint or "--check")
