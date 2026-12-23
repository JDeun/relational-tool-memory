"""Single-notice source decisions made before requesting any second view."""

import math

import rtm_repair_memodaycontext_layer as baseline
import rtm_repair_memodayscope_layer as scope
import torch
from torch import nn
from torch.nn import functional as F

MODES = ("internal", "matched", "linearF", "linearH", "mlp")


def centers(train):
    """Reference activations for both sites, estimated on training notices only."""
    return {key: train[key].float().mean(0) for key in ("h", "final")}


def feature(rec, center, key):
    return scope.normalized(rec[key].float(), center[key])


def steer(tail, rec, center, weights):
    gate = scope.linear(feature(rec, center, "h"), weights[0]).tanh()
    logits, change = scope.source_logits(tail, rec, gate[:, None] * weights[1])
    return logits[:, 0] - logits[:, 1], logits, change, gate


def score(tail, rec, center, weights, mode):
    """One margin per request. A nonnegative margin favors the old commitment."""
    if mode == "internal":
        return steer(tail, rec, center, weights)[0]
    if mode == "matched":
        h = feature(rec, center, "h") @ weights[0]
        final = feature(rec, center, "final") @ weights[1]
        return (h + final) / math.sqrt(2 * weights.shape[-1])
    if mode in ("linearF", "linearH"):
        key = "final" if mode == "linearF" else "h"
        return scope.linear(feature(rec, center, key), weights)
    if mode == "mlp":
        return weights.score(feature(rec, center, "h"))
    raise ValueError("Unknown single-notice reader")


def fit(tail, train, signs, seed, mode):
    if (
        mode not in MODES
        or signs.shape != (128,)
        or signs.dtype != torch.long
        or (signs.abs() != 1).any()
        or any(train[k].shape != (128, tail.width) for k in ("h", "final"))
    ):
        raise ValueError("Expected a single-view reader and 128 signed notices")
    center = centers(train)
    device = signs.device
    torch.manual_seed(seed)
    two_vectors = mode in ("internal", "matched")
    if mode == "mlp":
        weights = baseline.Binding(tail.width, True).to(device)
        params = weights.parameters()
    else:
        shape = (2, tail.width) if two_vectors else (tail.width,)
        weights = nn.Parameter(torch.randn(shape, device=device) * 0.01)
        params = [weights]
    opt = torch.optim.AdamW(
        params, lr=0.004 if two_vectors else 0.0015, weight_decay=0.01, foreach=False
    )
    losses = []
    with torch.enable_grad():
        for step, index in enumerate(baseline.schedule(seed, device)):
            if step in (256, 352):
                opt.param_groups[0]["lr"] *= 0.35
            # Preserve the old training draw order while discarding the order ID.
            p = index // 32
            margin = score(tail, scope.pick(train, p), center, weights, mode)
            loss = F.binary_cross_entropy_with_logits(margin, (signs[p] > 0).float())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(loss.detach())
    if mode == "mlp":
        weights = weights.eval().requires_grad_(False)
    else:
        weights = weights.detach()
    return weights, torch.stack(losses)
