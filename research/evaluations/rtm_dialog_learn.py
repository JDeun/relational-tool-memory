"""Learn transition beliefs using archived observable agreement, no codec identities."""

import functools
import operator
from collections import defaultdict
from math import log, sqrt

import numpy as np


def features(book):
    first = np.asarray(book["first"], dtype=object)
    second = np.asarray(book["second"], dtype=object)
    m = first[:, :, None] == first[:, None, :]
    k = (second[:, :, :, None] == second[:, :, None, :]) & m[:, None, :, :]
    n = first.shape[1]
    return np.concatenate(
        (
            m.reshape(len(first), -1),
            k.reshape(-1, n * n),
            np.eye(n, dtype=bool).reshape(1, -1),
        )
    ).T.astype(float)


def quadratic(x):
    r, c = np.triu_indices(x.shape[1], 1)
    return np.column_stack((x, x[:, r] * x[:, c]))


def ridge(train, y, *tests):
    # Fit an intercept with no penalty, shrink each varying column equally.
    train = np.asarray(train, dtype=float)
    mean = train.mean(0)
    scale = train.std(0)
    scale[scale < 1e-10] = 1.0
    z = (train - mean) / scale
    a = y.mean()
    if z.shape[1] <= len(z):
        coef = np.linalg.solve(z.T @ z + np.eye(z.shape[1]), z.T @ (y - a))
    else:
        coef = z.T @ np.linalg.solve(z @ z.T + np.eye(len(z)), y - a)
    return [((np.asarray(t, dtype=float) - mean) / scale) @ coef + a for t in tests]


def masses(values, n):
    a = np.rint(np.exp(np.clip(values, 0.0, log(32))) * 1_000_000)
    if not np.isfinite(a).all():
        raise ValueError("nonfinite beliefs")
    return a.reshape(n, n).astype(np.int64).tolist()


def direct(x, y, z):
    n = int(sqrt(len(z)))
    same = x[:, -1] == 1
    stay = y[same].mean()
    move = y[~same].mean()
    groups = defaultdict(list)
    for row, count in zip(x, y, strict=True):
        groups[tuple(row)].append(count)
    pattern = np.array(
        [np.mean(groups[tuple(row)]) if tuple(row) in groups else move for row in z]
    )
    (linear,) = ridge(x, np.log(y), z)
    (quad,) = ridge(quadratic(x), np.log(y), quadratic(z))
    return {
        "uniform": [[1] * n for _ in range(n)],
        "stay": masses(np.log(np.where(z[:, -1], stay, move)), n),
        "linear": masses(linear, n),
        "quad": masses(quad, n),
        "pattern": masses(np.log(pattern), n),
    }, int(sum(tuple(row) in groups for row in z))


def internal(tag, x, y, z):
    import rtm_qwen3_stream as stream
    import torch
    import torch.nn.functional as F

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with torch.inference_mode():
        cfg, _, tensors = stream.load(tag)
        layer = stream.block(cfg, tensors, 0)
        basis = stream.weight(tensors["token_embd.weight"], np.arange(32, 106))
        norm = layer.post_attention_layernorm
        ff = layer.mlp
        # Deduplication is pointwise. Only train rows enter the fit.
        unique, back = np.unique(np.vstack((x, z)), axis=0, return_inverse=True)
        signed = torch.from_numpy(unique.astype(np.float32)) * 2 - 1
        relation = signed @ basis[1:] / sqrt(x.shape[1])
        h = torch.cat((basis[0] + relation, basis[0] - relation, basis[0:1]))
        out = h + ff(norm(h))
        # Repeat the same residual map outside the module using raw matrices.
        r = h * torch.rsqrt(h.square().mean(-1, keepdim=True) + cfg.rms_norm_eps)
        r = r * norm.weight
        v = F.silu(F.linear(r, ff.gate_proj.weight)) * F.linear(r, ff.up_proj.weight)
        external = h + F.linear(v, ff.down_proj.weight)
        if not torch.equal(out, external):
            raise AssertionError("external reconstruction failed")
        train = out[back[: len(x)]].numpy()
        positive = out[back[len(x) :]].numpy()
        reverse = out[len(unique) + back[len(x) :]].numpy()
        erased = np.repeat(out[-1:].numpy(), len(z), axis=0)
        pos, rev, empty = ridge(train, np.log(y), positive, reverse, erased)
        n = int(sqrt(len(z)))
        blank = masses(empty, n)
        if len(set(functools.reduce(operator.iadd, blank, []))) != 1:
            raise AssertionError("reset did not yield a uniform posterior")
        return {"q" + tag: masses(pos, n), "reverse" + tag: masses(rev, n)}, {
            "equal_residuals": len(h),
            "hidden": cfg.hidden_size,
            "erased_distinct": 1,
            "weights_sha256": stream.DIGEST[tag],
        }


def train_beliefs(train, counts, test):
    x, z = features(train), features(test)
    y = np.asarray(counts, dtype=float).ravel()
    assert x.shape == z.shape == (1024, 73) and y.shape == (1024,)
    beliefs, matched = direct(x, y, z)
    checks = {"matched": matched}
    for tag in ("06", "17"):
        more, checks[tag] = internal(tag, x, y, z)
        beliefs.update(more)
    return beliefs, checks
