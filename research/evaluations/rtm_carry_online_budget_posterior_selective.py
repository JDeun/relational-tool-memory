"""R4365-4374. Start both update fractions at one when the write is disabled."""

import json
import sys
from types import SimpleNamespace
from unittest.mock import patch

import rtm_carry_online_budget_posterior_pair as prior
import torch

dual = prior.dual
untied = prior.untied
ROOT = prior.ROOT
REGISTER = "96021e3e35cd760b3e59e8495c0deb58919d4777"
TIMES = ROOT / "rtm-autoresearch-4374-selective-times.json"


def output(seed):
    return (
        ROOT / f"rtm-autoresearch-{4365 + dual.train.SEEDS.index(seed)}-selective.npz"
    )


def alt(arm, seed):
    assert arm == "selective"
    return (
        ROOT
        / f"rtm-autoresearch-{4370 + dual.train.SEEDS.index(seed)}-selective-direct.npz"
    )


def factors(z):
    u, v = prior.base.ratio(z).unbind(-1)
    return torch.stack([u, v, u * v], -1)


def material():
    with patch.object(prior, "factors", factors):
        batch, info = prior.material()
    assert info["grid"]["pair"] == [1.0, 1.0]
    return batch, info


def prepare():
    return material()[0]


def loss(reader, items, kind, w, group):
    with patch.object(prior, "factors", factors):
        return prior.loss(reader, items, kind, w, group)


def independent():
    timing = {}
    task = SimpleNamespace(prepare=prepare, output=output)
    with (
        patch.object(untied, "path", alt),
        patch.object(untied.base.base, "loss", loss),
    ):
        untied.fit("selective", task, timing)
    with TIMES.open("x") as f:
        print(json.dumps(timing, indent=2, sort_keys=True, allow_nan=False), file=f)


def check():
    z = torch.tensor(
        [[0.0, 0.0], [-1.0, 1.0], [1.0, -1.0]], dtype=torch.float64, requires_grad=True
    )
    m = factors(z)
    assert (
        (m[0] == 1).all()
        and m[1, 0] < 1
        and m[1, 1] == 1
        and m[2, 0] == 1
        and m[2, 1] < 1
    )
    assert (torch.autograd.grad(m.sum(), z)[0][0] == 2).all()
    torch.autograd.gradcheck(factors, (z[1:],))
    print(json.dumps(material()[1], indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    torch.set_num_threads(4)
    if sys.argv[1] == "--check":
        check()
    elif sys.argv[1] == "--independent":
        independent()
    else:
        with (
            patch.object(dual, "prepare", prepare),
            patch.object(dual, "loss", loss),
            patch.object(dual, "output", output),
        ):
            dual.run(sys.argv[1])
