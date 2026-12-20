"""Replay signed exemplar transfers through the final frozen feed-forward layer."""

from time import perf_counter

import numpy as np
import rtm_context_bind as tail
import torch

ARMS = ("joint", "permutation", "unit", "opposite", "off")
SEED = 594102
_TRAIN = 16
_TOOLS = 64


def _validate(name, x, question, related):
    if name not in ("qwen", "gemma") or x["mlpInput"].ndim != 4 or x["gate"].ndim != 4:
        raise ValueError("Expected a known backbone and grouped displays")
    d = x["mlpInput"].shape[-1]
    for key, width in (
        ("mlpInput", d),
        ("residual", d),
        ("gate", x["gate"].shape[-1]),
        ("logits", 2),
    ):
        rows = x[key]
        if (
            rows.shape != (_TOOLS, 4, 2, width)
            or rows.dtype.kind != "f"
            or not np.isfinite(rows).all()
        ):
            raise ValueError(f"Invalid frozen {key} records")
    ids = np.asarray(question["tokenIds"])
    if (
        d < 1
        or ids.shape != (2,)
        or ids.dtype.kind not in "iu"
        or ids[0] == ids[1]
        or ids.min() < 0
        or related.shape != (_TOOLS, 4, 3)
        or related.dtype != np.float64
        or not (np.abs(related) <= 1).all()
    ):
        raise ValueError("Invalid label alphabet or signed relationship scores")


@torch.enable_grad()
def _gradients(net, name, x, question):
    """Differentiate the actual softcapped A-minus-B margin at each original input."""
    text = net.model.language_model
    n = _TOOLS * 4 * 2
    values, residual, gate = (
        torch.from_numpy(x[key].reshape(n, x[key].shape[-1]))
        for key in ("mlpInput", "residual", "gate")
    )
    ids, cap = list(question["tokenIds"]), question["softcap"]
    weight = net.lm_head.weight[ids].detach().double().T
    expected = x["logits"].reshape(n, 2)
    gradient = np.empty(values.shape, dtype=np.float32)
    worst = 0.0
    for start in range(0, n, 16):
        sl = slice(start, start + 16)
        leaf = values[sl].float().clone().requires_grad_(True)
        h = tail.resume(text, leaf[None], residual[None, sl], gate[None, sl], name)
        logits = h[0].double() @ weight
        if cap:
            logits = cap * (logits / cap).tanh()
        gap = float(abs(logits.detach().numpy() - expected[sl]).max())
        if not np.isfinite(gap) or gap > 0.001:
            raise ArithmeticError(f"No-write gradient replay mismatch {gap}")
        worst = max(gap, worst)
        (grad,) = torch.autograd.grad((logits[:, 0] - logits[:, 1]).sum(), leaf)
        gradient[sl] = grad.detach().numpy()
    if not np.isfinite(gradient).all():
        raise ArithmeticError("Nonfinite input derivatives")
    return gradient.reshape(_TOOLS, 4, 2, -1), worst


def _fit(grad, logits):
    # Only the first 128 displays may determine direction, sensitivity and amplitude.
    g = grad[:_TRAIN].reshape(128, -1).astype(float)
    lengths = np.linalg.norm(g, axis=1, keepdims=True)
    if (lengths <= 0).any():
        raise ValueError("Missing training gradient")
    mean = (g / lengths).mean(axis=0)
    norm = np.linalg.norm(mean)
    if not norm > 0:
        raise ValueError("Undefined training direction")
    d = (mean / norm).astype(np.float32)
    k = np.median(g @ d.astype(float))
    ab = logits[:_TRAIN].astype(float)
    gap = ab[..., 0] - ab[..., 1]
    margin = (gap[..., 0] - gap[..., 1]) / 2
    scale = np.sqrt(np.mean(margin**2))
    if not (np.isfinite(k) and k > 0 and np.isfinite(scale)):
        raise ValueError("Invalid training sensitivity or amplitude")
    return d, k, scale


def _replay(net, name, x, question, tool, related, d, perm, k, scale, roles):
    i, f, rank, order = np.indices((4, 2, 3, 2)).reshape(4, -1)
    j = rank + (rank >= i)
    target = x["mlpInput"][tool, j, order].astype(float)
    cap = 0.1 * np.linalg.norm(target, axis=1)
    signed = (1 - 2 * roles[f]) * (1 - 2 * order) * scale
    step = np.clip(signed * related[tool, i, rank] / k, -cap, cap)
    unit_step = np.clip(signed / k, -cap, cap)
    delta = step[:, None] * d
    values = np.stack(
        (
            target + delta,
            target + delta[:, perm],
            target + unit_step[:, None] * d,
            target - delta,
            target,
        )
    )
    rows = {key: x[key][tool, j, order] for key in ("residual", "gate")}
    h = tail.forward_tail(net, rows, values, name)
    y = tail.logits(net, h, list(question["tokenIds"]), question["softcap"])
    if y.shape != (5, 48, 2) or not np.isfinite(y).all():
        raise ArithmeticError("Invalid transfer logits")
    gap = float(abs(y[-1] - x["logits"][tool, j, order]).max())
    if gap > 0.001:
        raise ArithmeticError(f"No-write replay mismatch {gap}")
    y = y.transpose(1, 0, 2).reshape(4, 2, 3, 2, 5, 2)
    return y, h.reshape(5, 4, 2, 3, 2, -1), step.reshape(4, 2, 3, 2), gap


@torch.no_grad()
def evaluate(net, name, x, meta, related):
    """Return raw paired logits, the training fit and a separate differential control."""
    question = meta["question"]
    _validate(name, x, question, related)
    start = perf_counter()
    grad, grad_error = _gradients(net, name, x, question)
    d, k, scale = _fit(grad, x["logits"])
    projected = grad.astype(float) @ d.astype(float)
    gradient_seconds = perf_counter() - start

    start = perf_counter()
    perm = np.random.default_rng(SEED).permutation(d.size)
    logits = np.empty((_TOOLS, 4, 2, 3, 2, 5, 2))
    step = np.empty((_TOOLS, 4, 2, 3, 2))
    main = extra = 0
    worst = grad_error
    checked = []
    evidence = []
    for tool in range(_TOOLS):
        inputs = (net, name, x, question, tool, related, d, perm, k, scale)
        roles = np.arange(2)
        y, h, s, error = _replay(*inputs, roles)
        logits[tool], step[tool] = y, s
        worst = max(worst, error)
        main += y.size // 2
        if tool in (40, 63):
            states = [h.numpy().copy()]
            for swap in (True, False):
                roles = roles[::-1].copy()
                yy, hh, ss, error = _replay(*inputs, roles)
                worst = max(worst, error)
                states.append(hh.numpy().copy())
                extra += yy.size // 2
                if not torch.equal(hh, h.flip(2) if swap else h):
                    raise ArithmeticError("Failed exchange or restoration")
                np.testing.assert_array_equal(yy, y[:, ::-1] if swap else y)
                np.testing.assert_array_equal(ss, s[:, ::-1] if swap else s)
            evidence.append(np.stack(states))
            checked.append(tool)
    status = {
        "replayError": worst,
        "restored": 0,
        "checkedTools": checked,
        "mainRows": main,
        "auditRows": extra,
        "forwardRows": main + extra,
        "gradientRows": int(projected.size),
        "totalRows": int(main + extra + projected.size),
        "gradientSeconds": gradient_seconds,
        "tailSeconds": perf_counter() - start,
    }
    return status, {
        "logits": logits,
        "exchangeTrace": np.stack(evidence),
        "grad": grad,
        "sensitivity": k,
        "direction": d,
        "scale": scale,
        "step": step,
        "projected": projected,
    }
