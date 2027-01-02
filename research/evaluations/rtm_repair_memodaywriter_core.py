"""Rank-four signed writes with separate directions for weak and strong evidence."""

import numpy as np
import torch
from rtm_repair_memodayearlygate_layer import compact


def coefficients(head, device):
    # The order is question, language, edge within a 16-example context.
    language = np.arange(16) // 4 % 2
    return {
        k: torch.as_tensor(a[language], device=device, dtype=torch.float32)
        for k, a in head.items()
        if k.startswith(("avgX_", "avgZ_"))
    }


def predict(t, head, key):
    loc, sd, w, bias = (head[key + "_" + part] for part in ("loc", "sd", "w", "bias"))
    return ((t - loc) / sd * w).sum(-1) + bias


def center(pair):
    return pair.mean(0), (pair[0] - pair[1]) * 0.5


def adjust(pair, s, head, params):
    """[2,N,16,D] → [T,N,16,D]. Swapping reports negates the residual."""
    a, b, v, u = params
    mid, diff = center(pair)
    sd = head["avgX_sd"]
    h = torch.tanh((diff / sd) @ a) * (
        2 * torch.sigmoid(((mid - head["avgX_loc"]) / sd) @ b)
    )
    return (h @ v) + (1 - s.abs()) * (h @ u)


def move(x, s, head, extra):
    delta = (x[0] - x[1]) * 0.5
    return s * (delta + head["avgX_sd"] * extra)


def apply_ffn(block, gemma, states):
    # All leading axes here are independent answer tokens.
    return compact(block, gemma, states.reshape(-1, 16, states.shape[-1])).reshape_as(
        states
    )


def read(block, gemma, arm, x, z, s, head, params):
    """One supervised route, or the corresponding plain and post-write controls."""
    if arm not in range(8):
        raise ValueError("Invalid writer path")
    extra = adjust(x, s, head, params) if arm in (0, 3, 4, 7) else 0.0
    key = "avgX" if arm in (3, 5) else "avgZ"
    if arm in (0, 1):
        translated = x[None] + move(x, s, head, extra)[:, None]
        states = apply_ffn(block, gemma, translated).mean(1)
    elif arm == 2:
        states = z.mean(0).expand(len(s), -1, -1, -1)
    elif arm == 7:
        states = z.mean(0) + move(x, s, head, extra)
    else:
        mean, diff = center(x if key == "avgX" else z)
        states = mean + s * (diff + head[key + "_sd"] * extra)
    return predict(states, head, key), extra, states


def init(width, device):
    rng = np.random.default_rng(955301)
    values = [rng.standard_normal((width, 4)) / np.sqrt(width) for _ in range(2)]
    values.extend(np.zeros((4, width)) for _ in range(2))
    return [
        torch.nn.Parameter(torch.tensor(v, device=device, dtype=torch.float32))
        for v in values
    ]


def fit(block, gemma, arm, x, z, head, s, target, steps=48):
    if arm not in (0, 3, 4) or any(p.requires_grad for p in block.parameters()):
        raise ValueError("Expected a frozen FFN with a trainable writer only")
    params = init(x.shape[-1], x.device)
    opt = torch.optim.AdamW(params, lr=0.002, weight_decay=0.01, foreach=False)
    losses, grads = [], []
    for j in range(steps + 1):
        opt.zero_grad(set_to_none=True)
        pred, extra, _ = read(block, gemma, arm, x, z, s, head, params)
        mse = (pred - target).square().mean()
        reg = extra.square().mean()
        loss = mse + 0.01 * reg
        losses.append(torch.stack([loss, mse, reg]).detach())
        if j == steps:
            break
        loss.backward()
        grads.append(
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        )
        opt.step()
    return {name: p.detach() for name, p in zip("ABVU", params, strict=True)} | {
        "loss": torch.stack(losses),
        "grad": torch.stack(grads),
        "fitPred": pred.detach(),
    }
