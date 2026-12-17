"""R1556. Reallocate only current rule-change versus inspection-fault mass."""

import argparse
from pathlib import Path

import rtm_age_audit_states_score as prior
import torch

train = prior.state.train
seal = train.seal
PATH = seal.root / "rtm-autoresearch-1556-cause.json.gz"
STATES = "020b71463ac4f56616eb3b4cb200ac2fb45d8ede957b4da9b017f3daec12b261"


def divide(num, den):
    return num / torch.where(den > 0, den, torch.ones_like(den))


def transform(inputs, states):
    x, q, prob, answers = inputs
    z = torch.as_tensor(states, dtype=torch.float64)
    assert z.shape == (*prob.shape, 4, 2)
    torch.testing.assert_close(answers, z[..., 1].sum(-1), atol=1e-9, rtol=0)
    c, f, r = z.sum(-1)[..., 1:].unbind(-1)
    diff = divide(z[..., 2, 1], f) - divide(z[..., 1, 1], c)
    relation = torch.stack([c, f, r, diff], -1).reshape(-1, 4)
    x = x.clone()
    # The original per-episode slot has a signed +/-1 receipt code whenever live.
    episode, related = train.w.query.base.INDICES
    live = x[:, list(episode)].abs().amax(-1) > 0
    x[:, list(related)] = torch.where(live[:, None], relation, 0.0).float()
    assert x.abs().max() <= 1
    return x, q, prob, z


def encoder(doc):
    def apply(inputs, key, block):
        x, q, prob, z = transform(inputs, doc[key]["states"])
        pre = torch.arange(64)[None, :] < torch.tensor(block["steps"])[:, None]
        assert x.reshape(*prob.shape, 8)[pre].count_nonzero() == 0
        return x, q, prob, z

    return apply


def update(z, s):
    c, f = z[..., 1, :], z[..., 2, :]
    k = (2 * s.double().reshape(c.shape[:-1]).tanh()).exp()[..., None]
    mass = (c + f).sum(-1, keepdim=True)
    ratio = divide(mass, (c + k * f).sum(-1, keepdim=True))
    return torch.stack((z[..., 0, :], c * ratio, f * k * ratio, z[..., 3, :]), -2)


def combine(prob, z, s):
    assert z.shape == (*prob.shape, 4, 2)
    p = update(z, s)[..., 1].sum(-1).clamp(0, 1)
    return prob * p + (1 - prob) * p.flip(-1), prob


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    assert not PATH.exists()
    states = prior.load(STATES)
    doc = train.run(parser.parse_args().checkpoint, combine, 1556, encoder(states))
    doc["states"] = STATES
    seal.b.fresh.write(PATH, doc)
    assert seal.b.fresh.read(PATH) == doc
    print(seal.sha(PATH))
