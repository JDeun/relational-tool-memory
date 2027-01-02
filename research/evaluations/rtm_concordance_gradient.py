"""Estimate a frozen block's A-minus-B sensitivity from 64 training displays."""

import numpy as np
import rtm_prefix_intervene as middle
import torch


def _batch(net, block, ids, labels):
    leaves = []

    def replace_last(module, args):
        hidden = args[0].detach()
        last = hidden[:, -1].detach().clone().requires_grad_(True)
        leaves.append(last)
        return (torch.cat((hidden[:, :-1], last[:, None]), dim=1), *args[1:])

    with torch.enable_grad():
        with block.register_forward_pre_hook(replace_last):
            out = net(input_ids=ids, use_cache=False, logits_to_keep=1)
        if len(leaves) != 1:
            raise ValueError("Expected one visit to the selected block")
        logits = out.logits[:, -1, labels].float()
        # Each batch row is an independent forward. Summing preserves the
        # individual derivatives without dividing them by the batch size.
        margin = (logits[:, 0] - logits[:, 1]).sum()
        (grad,) = torch.autograd.grad(margin, leaves[0])
    if not torch.isfinite(logits).all() or not torch.isfinite(grad).all():
        raise ValueError("Nonfinite training logits or gradients")
    return grad.detach().float().cpu().numpy(), logits.detach().cpu().numpy()


def _direction(grad):
    raw = grad.astype(np.float64)
    norms = np.linalg.norm(raw, axis=1, keepdims=True)
    if not (norms > 0).all():
        raise ValueError("Undefined per-display direction")
    mean = (raw / norms).mean(axis=0)
    size = np.linalg.norm(mean)
    if not size > 0:
        raise ValueError("Undefined mean direction")
    direction = (mean / size).astype(np.float32)
    sensitivity = np.median(raw @ direction.astype(np.float64))
    if not np.isfinite(sensitivity) or sensitivity <= 0:
        raise ValueError("Nonpositive median sensitivity")
    return direction, sensitivity


def fit(net, tok, texts, block, labels):
    """Return traces in supplied order without using answer labels or updating weights."""
    texts = np.asarray(texts)
    labels = np.asarray(labels)
    if texts.shape != (64,) or texts.dtype.kind != "U":
        raise ValueError("Expected 64 training strings")
    if (
        labels.shape != (2,)
        or labels.dtype.kind not in "iu"
        or labels.min() < 0
        or labels[0] == labels[1]
    ):
        raise ValueError("Expected two distinct choice token IDs")
    if net.training or any(
        p.requires_grad or p.grad is not None for p in net.parameters()
    ):
        raise ValueError("Expected a frozen model in evaluation mode without gradients")

    rows = {}
    for indices, ids in middle.run.reader.batches(tok, texts):
        grad, logits = _batch(net, block, ids, labels.tolist())
        for i, g, scores, tokens in zip(indices, grad, logits, ids, strict=True):
            if i in rows:
                raise ValueError("Repeated training row")
            rows[i] = (g, scores, tokens.cpu().numpy())
    if set(rows) != set(range(64)) or any(p.grad is not None for p in net.parameters()):
        raise ValueError("Incomplete training trace or unexpected parameter gradient")
    gradients, logits, tokens = zip(*(rows[i] for i in range(64)), strict=True)
    grad = np.stack(gradients)
    direction, sensitivity = _direction(grad)
    return {
        "grad": grad,
        "gradLogits": np.stack(logits),
        "gradLengths": np.array([len(t) for t in tokens], dtype=np.int64),
        "gradTokens": np.concatenate(tokens).astype(np.int64, copy=False),
        "direction": direction,
        "sensitivity": sensitivity,
    }
