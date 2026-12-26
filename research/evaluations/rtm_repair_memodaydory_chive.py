"""CHIVE compares ANISE writes with the compressed path at untrained weights."""

import json
import math
from itertools import product

import rtm_repair_memodaydory_anise as a
import torch

SEEDS = (1763301, 1763302, 1763303)
REQUIRED = ("mid", "late")
SCORE_TOL = 1e-9
GRAD_TOL = 1e-8


def mock_batch():
    """Use all 32 histories and every action/sign pair, fixed across all checks."""
    g = torch.Generator().manual_seed(SEEDS[0])
    z = torch.tensor(list(product((-1, 1), repeat=5)), dtype=a.DT)
    n = len(z)
    q = torch.tensor([1 / 8, 1 / 2, 7 / 8], dtype=a.DT)[
        torch.randperm(n, generator=g) % 3
    ]
    pair = torch.randperm(n, generator=g) % 12
    actions, signs = pair // 2, pair % 2
    now = torch.rand((n, 4), generator=g, dtype=a.DT) + 0.1
    now = now / now.sum(-1, keepdim=True)
    plus = 0.1 + 0.8 * torch.rand((n, 6, 4), generator=g, dtype=a.DT)
    links = now[:, None, None, :] * torch.stack((1 - plus, plus), dim=2)
    chosen = links[torch.arange(n), actions, signs]
    later = chosen / chosen.sum(-1, keepdim=True)
    return z, q, actions, signs, now, links, later


def _evaluate(stack, initial, mode, batch, *, compressed):
    params = [p.detach().clone().requires_grad_() for p in initial]
    with torch.no_grad():
        outputs = a.forward(stack, params, mode, batch, exact=compressed)
    loss = a.loss(stack, params, mode, batch, exact=compressed)
    grads = torch.autograd.grad(loss, params)
    return (*outputs, loss.detach(), torch.cat([g.flatten() for g in grads]))


def _max_abs(delta):
    value = delta.abs().max().item()
    if not math.isfinite(value):
        raise ArithmeticError("Nonfinite CHIVE comparison")
    return value


def compare(stack, initial, mode, batch):
    now, joint, end, loss, grad = _evaluate(
        stack, initial, mode, batch, compressed=False
    )
    alt_now, alt_joint, alt_end, alt_loss, alt_grad = _evaluate(
        stack, initial, mode, batch, compressed=True
    )
    # Compare raw scores between paths. Only the within-path check between
    # joint log mass and post-observation logits permits a rowwise offset.
    scores = {
        "now_logits": _max_abs(now - alt_now),
        "now_prob": _max_abs(now.softmax(-1) - alt_now.softmax(-1)),
        "joint_prob": _max_abs(joint.exp() - alt_joint.exp()),
        "joint_logp": _max_abs(joint - alt_joint),
        "after_logits": _max_abs(end - alt_end),
    }
    gradient = _max_abs(grad - alt_grad)
    selected = joint[torch.arange(len(now)), batch[2], batch[3]]
    offset = end - selected
    return {
        "mode": mode,
        "max_abs": scores,
        "loss_abs": _max_abs(loss - alt_loss),
        "gradient_max_abs": gradient,
        "gradient_elements": grad.numel(),
        "within_tolerance": max(scores.values()) <= SCORE_TOL and gradient <= GRAD_TOL,
        "readout_offset_spread": _max_abs(offset.amax(-1) - offset.amin(-1)),
        "decision_disagreements": (selected.argmax(-1) != end.argmax(-1)).sum().item(),
    }


def report():
    a.r.a.t.setup()
    batch = mock_batch()
    checks = []
    for seed in SEEDS:
        stack, initial = a.r.a.t.make(seed), a.r.parameters(seed)
        for mode in a.MODES:
            checks.append({"seed": seed, **compare(stack, initial, mode, batch)})
    required = [c for c in checks if c["mode"] in REQUIRED]
    return {
        "rows_per_setting": len(batch[0]),
        "tokens": [4, 5, 6],
        "required_modes": list(REQUIRED),
        "score_tolerance": SCORE_TOL,
        "gradient_tolerance": GRAD_TOL,
        "passed": len(required) == len(SEEDS) * len(REQUIRED)
        and all(c["within_tolerance"] for c in required),
        "checks": checks,
    }


if __name__ == "__main__":
    print(json.dumps(report(), sort_keys=True, allow_nan=False))
