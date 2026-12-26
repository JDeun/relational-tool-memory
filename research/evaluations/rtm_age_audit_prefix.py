"""R1561. Use already observed evidence before the first extra confirmation."""

import argparse
from pathlib import Path

import rtm_age_audit_cause as cause
import torch

train, seal = cause.train, cause.seal
PATH = seal.root / "rtm-autoresearch-1561-prefix.json.gz"


def prefix(inputs, steps):
    x, q, prob, z = inputs
    n = len(prob)
    assert prob.shape == (n, 64, 2)
    clock = torch.arange(64)[None, :]
    pre = clock < torch.as_tensor(steps)[:, None]
    assert pre[:, 0].all()
    idx = (pre & (clock > 0))[..., None, None]
    assert torch.equal(z[:, :, 0][pre], z[:, :, 1][pre])
    c, f, r = z.sum(-1)[..., 1:].unbind(-1)
    p = 2 * z[..., 1].sum(-1) - 1
    old = torch.nn.functional.pad(
        torch.stack([c, f, r, p], -1)[:, :-1], (0, 0, 0, 0, 1, 0)
    )
    diff = cause.divide(z[..., 2, 1], f) - cause.divide(z[..., 1, 1], c)
    rel = torch.stack([c, f, r, diff], -1)
    episode, relation = train.w.query.base.INDICES
    mem = torch.zeros_like(x).reshape(n, 64, 2, 8)
    mem[..., list(episode)] = old.float()
    mem[..., list(relation)] = rel.float()
    ctx = torch.stack([p, c + f, r, clock.double()[..., None].expand_as(p) / 63], -1)
    out = torch.where(idx, mem, x.reshape_as(mem))
    query = torch.where(idx, ctx, q.reshape_as(ctx))
    for arr in (out, query):
        assert arr[:, 0].count_nonzero() == 0
        assert arr.abs().max() <= 1 + 1e-10
        assert torch.equal(arr[:, :, 0][pre], arr[:, :, 1][pre])
    return out.flatten(0, 2), query.flatten(0, 2), prob, z


def encoder(doc):
    base = cause.encoder(doc)

    def apply(inputs, key, block):
        return prefix(base(inputs, key, block), block["steps"])

    return apply


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    assert not PATH.exists()
    states = cause.prior.load(cause.STATES)
    doc = train.run(
        parser.parse_args().checkpoint, cause.combine, 1561, encoder(states)
    )
    doc["states"] = cause.STATES
    seal.b.fresh.write(PATH, doc)
    assert seal.b.fresh.read(PATH) == doc
    print(seal.sha(PATH))
