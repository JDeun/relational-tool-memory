"""Learn the deployed twofold signed write at its actual radius."""

import torch
from rtm_repair_memodaycausewrite_core import init, parts
from rtm_repair_memodaywriter_core import apply_ffn, center, predict


def evaluate(block, gemma, arm, x, z, s, head, params):
    odd, even = parts(x, head, params)
    extra = s * odd + even
    pair = z if arm == 3 else x
    key = "avgX" if arm == 2 else "avgZ"
    mid, diff = center(pair)
    move = s * diff + head[("avgZ" if arm == 3 else "avgX") + "_sd"] * extra
    if arm == 0:
        state = apply_ffn(block, gemma, mid + move)
    elif arm == 1:
        state = apply_ffn(block, gemma, x[None] + move[:, None]).mean(1)
    elif arm in (2, 3):
        state = mid + move
    else:
        raise ValueError("Invalid training arm")
    return predict(state, head, key), extra, state


def fit(block, gemma, arm, x, z, head, s, target, steps=48):
    if arm not in range(4) or any(p.requires_grad for p in block.parameters()):
        raise ValueError("Only the adapter may change")
    params = init(x.shape[-1], x.device)
    opt = torch.optim.AdamW(params, lr=0.002, weight_decay=0.01, foreach=False)
    losslog, grad = [], []
    for j in range(steps + 1):
        opt.zero_grad(set_to_none=True)
        output, extra, _ = evaluate(block, gemma, arm, x, z, s, head, params)
        if j == 0:
            initial = output.detach().clone()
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
        "initialPred": initial,
    }
