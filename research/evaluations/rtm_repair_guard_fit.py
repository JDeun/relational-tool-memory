"""Fit a single intent-conditioned write and two matched residual readers."""

from time import perf_counter

import numpy as np
import rtm_repair_equivariant_run as prev
import rtm_repair_tied_fusion as fusion
import torch
from torch import nn

old = prev.old


def encode(features, parts, raw, score):
    """Append a signed, clipped intent interaction to the eight product inputs."""
    if features.shape[-2:] != (2, 6) or parts.shape[-2:] != (2, 2):
        raise ValueError("Expected two six-feature channels and two paired histories")
    product = fusion.product(features, parts, raw, True)
    s = torch.as_tensor(score, device=product.device)
    if not torch.isfinite(s).all() or not torch.isfinite(product).all():
        raise ValueError("Nonfinite intent or product input")
    factor = torch.broadcast_to(s.clamp(-1, 1), product.shape[:-1]).to(product.dtype)
    return torch.cat((product, factor[..., None] * product), dim=-1)


def direct(head, x, raw):
    """Apply a saved direct head once, including its no-write offset."""
    return head(x).squeeze(-1).double() + raw


def fit(seed, read, features, raw, score, v, z, j, dim):
    """Train on 32 actions and their 32 literal counterparts per Adam update."""
    torch.manual_seed(seed)
    start = perf_counter()
    if (
        features.shape != (96, 2, 6)
        or raw.shape != (96,)
        or score.shape != (96,)
        or dim < 2
        or not all(torch.isfinite(x).all() for x in (features, raw, score))
    ):
        raise ValueError("Expected 48 paired tickets and finite frozen features")
    rows, ids, y = (np.asarray(z[k][j]) for k in ("row", "ids", "target"))
    if (
        rows.shape != (4096,)
        or rows.dtype.kind not in "iu"
        or rows.min() < 0
        or rows.max() >= 48
        or ids.shape != (4096, 2)
        or ids.dtype.kind not in "iu"
        or ids.min() < 0
        or ids.max() >= len(v["part"])
        or y.shape != (4096,)
        or not np.isfinite(y).all()
        or y.min() < -1e-12
        or y.max() > 1 + 1e-12
    ):
        raise ValueError("Invalid training indices or targets")
    prev.check_blocks(rows, ids, v["reverse"], y)
    target = torch.as_tensor(y, dtype=torch.double)
    ix = np.stack((rows, rows + 48))
    parts = torch.from_numpy(v["part"][ids])
    with torch.no_grad():
        x = encode(features[ix], parts, raw[ix], score[ix])
    if x.shape != (2, 4096, 16):
        raise ValueError("Unexpected paired encoding")

    inputs = x.shape[-1]
    matrix = nn.Parameter(torch.randn(inputs, dim) * 0.01)
    width = (matrix.numel() - 1) // (inputs + 2)
    heads = [
        nn.Linear(inputs, 1),
        nn.Sequential(nn.Linear(inputs, width), nn.Tanh(), nn.Linear(width, 1)),
    ]
    optim = [
        torch.optim.Adam(params, lr=0.003)
        for params in ([matrix], *(m.parameters() for m in heads))
    ]
    curves = []
    for batch in np.arange(len(rows)).reshape(128, 32):
        idx = ix[:, batch].reshape(-1)
        slot = read(idx)
        tx = x[:, batch].reshape(64, inputs)
        base = raw[idx].detach()
        delta = old.bounded(tx @ matrix)
        _, logits = slot.read(old.write(slot, delta))
        if logits.shape != (64, 2, 2) or not torch.isfinite(logits).all():
            raise ArithmeticError("Invalid paired replay logits")
        answers = [old.balance(logits), *(direct(head, tx, base) for head in heads)]
        action = torch.stack(
            [prev.objective(a[:32], target[batch], True) for a in answers]
        )
        literal = torch.stack(
            [nn.functional.smooth_l1_loss(a[32:], base[32:]) for a in answers]
        )
        loss = action + 0.5 * literal
        if not torch.isfinite(loss).all():
            raise ArithmeticError("Unstable paired training")
        for opt in optim:
            opt.zero_grad()
        loss.sum().backward()
        for opt in optim:
            opt.step()
        curves.append(torch.stack((loss, action, literal)).detach())

    matrix = matrix.detach()
    record = {
        f"ext{h}_{key}": p.detach().numpy()
        for h, head in enumerate(heads)
        for key, p in head.state_dict().items()
    }
    record["matrix"] = matrix.numpy()
    if not all(np.isfinite(x).all() for x in record.values()):
        raise ArithmeticError("Nonfinite fitted parameters")
    record["loss"], record["actionLoss"], record["literalLoss"] = torch.stack(
        curves, dim=1
    ).numpy()
    return matrix, heads, record, perf_counter() - start
