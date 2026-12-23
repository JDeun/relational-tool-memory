"""Two-address relation memory and a shared early readout on a frozen backbone."""

from contextlib import ExitStack

import numpy as np
import torch
from rtm_repair_memodaybranch_text import _piece, _symbol
from torch import nn


class Binding(nn.Module):
    """Keep two tool embeddings and two independent addresses on device."""

    def __init__(self, net, tok, symbols, probabilities):
        super().__init__()
        table = net.model.language_model.embed_tokens
        ids = torch.tensor(
            [_symbol(tok, str(s)) for s in symbols], device=table.weight.device
        )
        if (
            len(symbols) != 2
            or len(set(symbols)) != 2
            or len(probabilities) != 2
            or not all(0 <= p <= 1 for p in probabilities)
        ):
            raise ValueError("Two distinct tools and two addresses required")
        keys = table(ids).detach().float()
        if (
            keys.ndim != 2
            or keys.shape[0] != 2
            or not torch.isfinite(keys).all()
            or not (keys[0] != keys[1]).any()
        ):
            raise ValueError("Two distinct finite keys required")
        prob = keys.new_tensor(probabilities).reshape(2, 1)
        slots = (1 - prob) * keys[0] + prob * keys[1]
        self.register_buffer("state", torch.cat((keys, slots), 0), persistent=False)

    def write(self, task, probability):
        if task not in (0, 1) or not 0 <= probability <= 1:
            raise ValueError("Invalid update")
        a, b = self.state[:2].unbind()
        p = a.new_tensor(probability)
        self.state[2 + task].copy_((1 - p) * a + p * b)

    def forward(self, task):
        if task not in (0, 1):
            raise ValueError("Unknown address")
        a, b = self.state[:2].unbind()
        axis = b - a
        return (
            torch.dot(self.state[2 + task] - a, axis) / torch.dot(axis, axis)
        ).clamp(0, 1)


def experience(ep, i, kind, flip=None):
    # No test label or report enters a write.
    if kind == 5:
        return 0.5
    bit = int(ep["choice"][i]) ^ int(i == flip)
    w = 1.0 if kind in (0, 1, 4) else float(ep["weight"][i])
    return w if bit else 1 - w


def remember(tail, tok, obs, ep, i, kind, flip=None):
    if i not in range(32) or kind not in (3, 4, 5):
        raise ValueError("Invalid binding")
    return Binding(
        tail.net,
        tok,
        obs["symbols"][i],
        [experience(ep, p, kind, flip) for p in (i, i + 32)],
    )


def prompt(tok, policy, question, report):
    line = (
        f"보고: {report}\n질문: {question}\n답:"
        if policy % 2
        else f"Report: {report}\nQuestion: {question}\nAnswer:"
    )
    return _piece(tok, line, first=True)


class _StopRead(Exception):
    """The early head has consumed its input. No later blocks are needed."""


def depth(net):
    total = len(net.model.language_model.layers)
    if total < 4:
        raise ValueError("At least four blocks required")
    return total, total // 2, (3 * total) // 4


def early(
    net,
    lines,
    device,
    *,
    binding=None,
    task=None,
    probability=None,
    transform=None,
    observer=None,
):
    """Read the last real token. Right-hand padding is outside each causal cone."""
    if not lines or any(not line for line in lines):
        raise ValueError("Empty token sequence")
    if binding is not None and probability is not None:
        raise ValueError("An internal read must not receive an external probability")
    mix = binding is not None or probability is not None
    if transform is not None and not mix:
        raise ValueError("Transform requires either internal or external evidence")
    if mix and len(lines) != 2:
        raise ValueError("Expected two independent report rows")
    layers = net.model.language_model.layers
    _, at, stop = depth(net)
    size = max(map(len, lines))
    ids = torch.tensor(
        [line + [line[-1]] * (size - len(line)) for line in lines], device=device
    )
    row = torch.arange(len(lines), device=device)
    col = torch.tensor([len(line) - 1 for line in lines], device=device)
    recorded = []
    routed = []

    def combine(module, args, kwargs):
        h = args[0] if args else kwargs["hidden_states"]
        if observer is not None:
            observer(h[row, col].float())
        if not mix:
            return None
        p = (
            binding(task)
            if binding is not None
            else h.new_tensor(probability, dtype=torch.float)
        )
        pair = h[row, col].float()
        out = h.clone()
        edit = (
            (1 - p) * pair[0] + p * pair[1] if transform is None else transform(pair, p)
        )
        out[row, col] = edit.to(h.dtype)
        routed.append(p)
        if args:
            return (out, *args[1:]), kwargs
        return args, {**kwargs, "hidden_states": out}

    def finish(module, args, kwargs):
        h = args[0] if args else kwargs["hidden_states"]
        if h.shape[:2] != ids.shape:
            raise ValueError("Block sequence changed")
        recorded.append(h[row, col].float())
        raise _StopRead

    with ExitStack() as hooks:
        if mix or observer is not None:
            hooks.enter_context(
                layers[at].register_forward_pre_hook(combine, with_kwargs=True)
            )
        hooks.enter_context(
            layers[stop].register_forward_pre_hook(finish, with_kwargs=True)
        )
        try:
            # Shared KV layers may slice the sequence before this head.
            # Keep every row's real end, which can precede the last padded token.
            keep = (
                0
                if hasattr(net.model.language_model, "first_kv_shared_layer_idx")
                else 1
            )
            net(input_ids=ids, use_cache=True, logits_to_keep=keep)
        except _StopRead:
            pass
    if len(recorded) != 1 or len(routed) != int(mix):
        raise ValueError("An intermediate hook was skipped or duplicated")
    return recorded[0], routed[0] if mix else None, ids.numel()


def fit(x, truth):
    if (
        x.shape[:3] != (64, 4, 2)
        or x.ndim != 4
        or truth.shape != x.shape[:3]
        or not np.isin(truth, [0, 1]).all()
    ):
        raise ValueError("Old training reports required")
    d = x.shape[-1]
    rows = []
    for lang in (0, 1):
        h = x[lang::2].reshape(-1, d).astype(np.float64)
        y = 2 * truth[lang::2].reshape(-1).astype(np.float64) - 1
        if y.sum() != 0:
            raise ValueError("Unbalanced old truth")
        mean = h.mean(0)
        sd = h.std(0)
        sd[sd == 0] = 1
        z = (h - mean) / sd
        coef = z.T @ np.linalg.solve(z @ z.T + 0.1 * d * np.eye(len(z)), y)
        rows.append({"mean": mean, "scale": sd, "coef": coef})
    return {k: np.stack([r[k] for r in rows]) for k in rows[0]}


def calibrate(tail, tok, obs, device, *, observer=None):
    lines = [
        prompt(tok, i, q, r)
        for i, q in enumerate(obs["trainQuestions"])
        for r in obs["trainReports"][i].flat
    ]
    parts = []
    for start in range(0, len(lines), 16):
        batch = lines[start : start + 16]
        parts.append(early(tail.net, batch, device, observer=observer)[0].cpu().numpy())
    train = np.concatenate(parts).reshape(64, 4, 2, -1)
    info = fit(train, obs["trainTruth"])
    return {"trainHidden": train, **info}


class Reader(nn.Module):
    def __init__(self, info, device):
        super().__init__()
        for k in ("mean", "scale", "coef"):
            self.register_buffer(
                k, torch.tensor(info[k], device=device, dtype=torch.float32)
            )

    def forward(self, hidden, lang):
        return ((hidden - self.mean[lang]) / self.scale[lang]) @ self.coef[lang]
