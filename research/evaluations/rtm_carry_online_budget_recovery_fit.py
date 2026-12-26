"""R4721-4735. Fit verified writes only on the predeclared recovery decision."""

import argparse
import json
from contextlib import contextmanager
from unittest.mock import patch

import rtm_carry_online_budget_verified_return as rule
import torch

original = rule.src.train
ROOT = original.ROOT
REGISTER = "eaf7cbe70cda7c726c35007d2c8335337f2e2cf0"
LOCK = "7b3ed1ef338a09d86ac46f08f79a6c714586157fe864cad7910d456e05c2ad5b"
REF = ROOT / "rtm-autoresearch-4700-verified-return.json"
TIMES = ROOT / "rtm-autoresearch-4735-recovery-times.json"
base_material = original.material


def path(seed, k="both"):
    start, name = {
        "both": (4721, "write"),
        "untied": (4726, "untied"),
        "replay": (4731, "replay"),
    }[k]
    return (
        ROOT
        / f"rtm-autoresearch-{start + original.SEEDS.index(seed)}-recovery-{name}.npz"
    )


def select(x, keep, b, c):
    gate = rule.choose(x.reshape(-1, 16).numpy())
    active = torch.from_numpy(gate.reshape(x.shape[:3])) & keep[..., None]
    assert active.shape == (2560, 2, 9) and keep.sum() * 9 == 32742
    use = active[..., None, None]
    lin = torch.where(use, b, 0.0)
    sq = torch.where(use, c, 0.0)
    assert not lin[~active].any() and not sq[~active].any()
    assert torch.equal(lin[active], b[active]) and torch.equal(sq[active], c[active])
    # Check the packed loss against physically dropping closed rows at fixed normalization.
    gen = torch.Generator().manual_seed(472101)
    logits = torch.randn(b.shape[:-1], generator=gen, dtype=b.dtype, requires_grad=True)

    def cost(z, left, right):
        s = z.tanh()
        parts = torch.stack([s.clamp_max(0), s.clamp_min(0)], -1)
        return ((right * parts - left) * parts).sum() / 2560

    total = cost(logits, lin, sq)
    small = cost(logits[active], b[active], c[active])
    g = torch.autograd.grad(total, logits)[0]
    ref = torch.autograd.grad(small, logits)[0]
    diff = max(float((total - small).detach().abs()), float((g - ref).abs().max()))
    assert diff < 1e-14 and not g[~active].any() and g.abs().max() > 0
    support = active.reshape(5, 2, 256, 2, 9).sum((1, 2, 4))
    stats = {
        "openByTrial": support.tolist(),
        "open": int(active.sum()),
        "total": int(keep.sum()) * 9,
        "nonzero": int((sq.sum((-2, -1)) > 0).sum()),
        "checkError": diff,
        "registration": REGISTER,
    }
    return (x, keep, lin, sq), stats


def checked():
    assert original.model.sha(REF) == LOCK
    (batch, locks, features), tables, hashes = base_material()
    items, stats = select(*batch)
    assert not torch.equal(items[2], batch[2])
    return ((items, locks, features), tables, hashes), stats


def material():
    return checked()[0]


@contextmanager
def fitted():
    with (
        patch.object(original, "material", material),
        patch.object(original, "path", path),
        patch.object(original, "TIMES", TIMES),
    ):
        yield


if __name__ == "__main__":
    torch.set_num_threads(4)
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("check", "train", "controls"))
    parser.add_argument("checkpoint", nargs="?")
    args = parser.parse_args()
    rule.check()
    if args.mode == "check":
        print(json.dumps(checked()[1], sort_keys=True, indent=2, allow_nan=False))
    elif not args.checkpoint:
        parser.error("checkpoint required")
    else:
        with fitted():
            if args.mode == "train":
                original.train(args.checkpoint)
            else:
                original.controls(args.checkpoint)
