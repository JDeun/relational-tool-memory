"""R4541–4550. Train matched readers on changes between two consecutive scores."""

import json
import math
import sys
from types import SimpleNamespace
from unittest.mock import patch

import rtm_carry_online_budget_posterior_selective as prior
import torch

dual = prior.dual
untied = prior.untied
ROOT = prior.ROOT
REGISTER = "7f8b2d22153b4b75fb9909c077121a0dd9308c5b"
TIMES = ROOT / "rtm-autoresearch-4550-innovation-times.json"
prepare = prior.prepare


def output(seed):
    return (
        ROOT / f"rtm-autoresearch-{4541 + dual.train.SEEDS.index(seed)}-innovation.npz"
    )


def alt(arm, seed):
    assert arm == "innovation"
    return (
        ROOT
        / f"rtm-autoresearch-{4546 + dual.train.SEEDS.index(seed)}-innovation-direct.npz"
    )


def innovation(z, mask):
    # Rows are ordered by history, then observed stage. No placeholder read.
    assert mask.shape[1] == 2 and mask[:, 0].all()
    start = mask.sum(1).cumsum(0) - mask.sum(1)
    before = z[start]
    chosen = start[mask[:, 1]]
    after = (z[chosen + 1] - z[chosen]) / math.sqrt(2)
    return (
        torch.empty_like(z)
        .index_copy(0, start, before)
        .index_copy(0, chosen + 1, after)
    )


def loss(reader, items, kind, w, group):
    x, keep, b, c = items
    mask = keep[group]
    rows = x[group][mask].reshape(-1, 2, 8)
    z = dual.read(reader, rows, w, kind).reshape(-1, 9, 2)
    m = prior.factors(innovation(z, mask))
    return prior.prior.packed(b[group][mask], c[group][mask], m) / len(group), len(rows)


def independent():
    timing = {}
    task = SimpleNamespace(prepare=prepare, output=output)
    with (
        patch.object(untied, "path", alt),
        patch.object(untied.base.base, "loss", loss),
    ):
        untied.fit("innovation", task, timing)
    with TIMES.open("x") as f:
        print(json.dumps(timing, indent=2, sort_keys=True, allow_nan=False), file=f)


def check():
    rng = torch.Generator().manual_seed(454101)
    for m in ([False] * 4, [True] * 4, [True, False, True, False]):
        mask = torch.tensor([[True, v] for v in m])
        z = torch.randn(
            (int(mask.sum()), 9, 2),
            generator=rng,
            dtype=torch.float64,
            requires_grad=True,
        )
        val = innovation(z, mask)
        reference = []
        for parts in torch.split(z, mask.sum(1).tolist()):
            reference.append(parts[0])
            if len(parts) == 2:
                reference.append((parts[1] - parts[0]) * math.sqrt(0.5))
        torch.testing.assert_close(val, torch.stack(reference), atol=1e-15, rtol=0)
        assert (prior.factors(innovation(torch.zeros_like(z), mask)) == 1).all()
        if all(m):
            same = z[::2].repeat_interleave(2, dim=0)
            assert (prior.factors(innovation(same, mask)[1::2]) == 1).all()
            changed = z.clone()
            changed[1::2] += 10
            torch.testing.assert_close(
                innovation(changed, mask)[::2], val[::2], atol=0, rtol=0
            )
        torch.autograd.gradcheck(
            lambda t, mask=mask: prior.factors(innovation(t, mask)),
            (z,),
            fast_mode=True,
        )
    (batch, _, _), info = prior.material()
    x, keep, b, c = batch
    assert keep[:, 0].all()
    assert torch.equal(keep.sum(), torch.tensor(3638))
    group = torch.randperm(len(x), generator=rng)[:64]
    w = dual.initial("mlp").requires_grad_()
    live = keep[group]
    cost, n = loss(None, batch, "mlp", w, group)
    raw = dual.read(None, x[group][live].reshape(-1, 2, 8), w, "mlp").reshape(-1, 9, 2)
    assert n == int(live.sum()) * 9
    other = 0.0
    for j, pair in enumerate(raw.split(live.sum(1).tolist())):
        for k in range(len(pair)):
            score = pair[0] if k == 0 else (pair[1] - pair[0]) * math.sqrt(0.5)
            m = prior.factors(score)
            a = b[group[j], k]
            d = c[group[j], k]
            other += torch.einsum("ij,ijk,ik->", m, d, m) - (a * m).sum()
    other /= len(group)
    g = torch.autograd.grad(cost, w)[0]
    h = torch.autograd.grad(other, w)[0]
    err = [float(abs(cost - other).detach()), float((g - h).abs().max())]
    assert max(err) < 1e-13
    print("change in evidence", err, info["maxError"], n, flush=True)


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
