"""R9620-21. A signed difference write and a common correction at active positions."""

import numpy as np
import torch
from rtm_repair_memodaywriter_core import apply_ffn, center, predict


def parts(x, head, weights):
    a, b, c, v, u = weights
    mean, delta = center(x)
    ctx = (mean - head["avgX_loc"]) / head["avgX_sd"]
    diff = delta / head["avgX_sd"]
    odd = (torch.tanh(diff @ a) * (2 * torch.sigmoid(ctx @ b))) @ v
    return odd, torch.tanh(ctx @ c) @ u


def shift(x, s, head, params, arm=0):
    odd, even = parts(x, head, params)
    if arm == 8:
        even = 0.0
    if arm == 9:
        odd = 0.0
    extra = s * odd + s.abs() * even
    delta = s * center(x)[1] + head["avgX_sd"] * extra
    return delta, extra


def evaluate(block, gemma, arm, x, z, s, head, params):
    if arm not in range(10):
        raise ValueError("Unknown cause-specific arm")
    key = "avgX" if arm in (3, 5) else "avgZ"
    extra = 0.0
    if arm in (0, 1, 8, 9):
        if arm == 1:
            delta = s * center(x)[1]
        else:
            delta, extra = shift(x, s, head, params, arm)
        state = apply_ffn(block, gemma, x[None] + delta[:, None]).mean(1)
    elif arm == 2:
        state = z.mean(0).expand(len(s), -1, -1, -1)
    elif arm == 7:
        delta, extra = shift(x, s, head, params)
        state = z.mean(0) + delta
    else:
        mean, diff = center(x if key == "avgX" else z)
        if arm in (3, 4):
            odd, even = parts(x, head, params)
            extra = s * odd + s.abs() * even
        state = mean + s * diff + head[key + "_sd"] * extra
    return predict(state, head, key), extra, state


def init(width, device):
    rng = np.random.default_rng(962001)
    vals = [rng.standard_normal((width, 4)) / np.sqrt(width) for _ in range(3)]
    vals.extend(np.zeros((4, width)) for _ in range(2))
    return [
        torch.nn.Parameter(torch.tensor(a, dtype=torch.float32, device=device))
        for a in vals
    ]


def fit(block, gemma, arm, x, z, head, s, target, steps=48):
    if arm not in (0, 3, 4) or any(p.requires_grad for p in block.parameters()):
        raise ValueError("Only the adapter may change")
    params = init(x.shape[-1], x.device)
    opt = torch.optim.AdamW(params, lr=0.002, weight_decay=0.01, foreach=False)
    losslog, grad = [], []
    for j in range(steps + 1):
        opt.zero_grad(set_to_none=True)
        output, extra, _ = evaluate(block, gemma, arm, x, z, s, head, params)
        mse = (output - target).square().mean()
        penalty = extra.square().mean()
        loss = mse + 0.01 * penalty
        losslog.append(torch.stack((loss, mse, penalty)).detach())
        if j == steps:
            break
        loss.backward()
        grad.append(
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        )
        opt.step()
    return {k: v.detach() for k, v in zip("ABCVU", params, strict=True)} | {
        "loss": torch.stack(losslog),
        "grad": torch.stack(grad),
        "fitPred": output.detach(),
    }
