"""Native, unpadded prompt capture and intervention checks on four-way tails."""

import numpy as np
import torch

_BATCH = 8


def _batches(lines, device):
    # Both families read the final token. Padding would change that query.
    lengths = {}
    for i, line in enumerate(lines):
        if not len(line):
            raise ValueError("Expected nonempty token sequences")
        lengths.setdefault(len(line), []).append(i)
    for indices in lengths.values():
        for start in range(0, len(indices), _BATCH):
            rows = indices[start : start + _BATCH]
            tokens = torch.tensor(
                [lines[i] for i in rows], dtype=torch.long, device=device
            )
            yield torch.tensor(rows, dtype=torch.long, device=device), tokens


def _check_logits(actual, expected):
    error = (actual - expected).abs().max().item()
    if not np.isfinite(error) or error > 0.003:
        raise ValueError(f"Native and replayed logits differ by {error}")


@torch.no_grad()
def collect(tail, tok, texts, device):
    """Return device tensors and unpadded token lists in original input order."""
    if (
        isinstance(texts, str)
        or not len(texts)
        or not all(isinstance(s, str) for s in texts)
    ):
        raise ValueError("Expected a nonempty sequence of strings")
    lines = [list(tok(str(s), add_special_tokens=True).input_ids) for s in texts]
    rec = {}
    for rows, tokens in _batches(lines, device):
        for name, values in tail.collect(tokens).items():
            if name not in rec:
                rec[name] = values.new_empty((len(lines), values.shape[1]))
            rec[name].index_copy_(0, rows, values)
    replay = tail.replay(rec["h"], rec["skip"], rec["aux"])
    _check_logits(rec["logits"], tail.project(replay))
    return rec, lines


@torch.no_grad()
def validate(tail, lines, prompt, delta, predicted, external=False):
    """Apply each edit during a full forward and check its four replayed logits."""
    if prompt.ndim != 1 or prompt.dtype != torch.long or not prompt.numel():
        raise ValueError("Expected a nonempty vector of prompt indices")
    n = len(prompt)
    if (
        delta.shape != (n, tail.width)
        or predicted.shape != (n, 4)
        or not delta.is_floating_point()
        or not predicted.is_floating_point()
        or not (prompt.device == delta.device == predicted.device)
    ):
        raise ValueError("Expected aligned edit vectors and four answer logits")
    indices = prompt.tolist()
    if min(indices) < 0 or max(indices) >= len(lines):
        raise ValueError("Unknown prompt")
    live = tail.live_external if external else tail.live
    logits = tail.weight.new_empty((n, 4))
    norms = tail.weight.new_empty(n)
    for rows, tokens in _batches([lines[i] for i in indices], prompt.device):
        y, norm = live(tokens, delta.index_select(0, rows))
        logits.index_copy_(0, rows, y)
        norms.index_copy_(0, rows, norm)
    _check_logits(logits, predicted)
    if not torch.isfinite(norms).all():
        raise ValueError("Nonfinite live displacement")
    return logits.cpu().numpy(), norms.cpu().numpy()


def _full(tail, final):
    logits = tail.head(final)
    if tail.cap:
        logits = tail.cap * (logits / tail.cap).tanh()
    return logits


@torch.no_grad()
def general(tail, tok, texts, device, initial, delta):
    """Measure disabled drift and original-to-forced KL over the full vocabulary."""
    n = len(texts)
    if (
        n != 120
        or initial["final"].shape != (n, tail.width)
        or delta.shape != initial["final"].shape
        or not delta.is_floating_point()
        or delta.device != initial["final"].device
    ):
        raise ValueError("Expected 120 ordinary prompts and unrelated edit vectors")
    after, _ = collect(tail, tok, texts, device)
    control = torch.empty((n, 4), device=device, dtype=torch.float64)
    for start in range(0, n, _BATCH):
        rows = slice(start, start + _BATCH)
        old = _full(tail, initial["final"][rows])
        disabled = _full(tail, after["final"][rows])
        drift = (old - disabled).abs().amax(-1)
        a = old.double().log_softmax(-1)
        forced = tail.replay(
            after["h"][rows] + delta[rows], after["skip"][rows], after["aux"][rows]
        )
        b = _full(tail, forced).double().log_softmax(-1)
        kl = (a.exp() * (a - b)).sum(-1)
        control[rows] = torch.stack((drift, kl, a.argmax(-1), b.argmax(-1)), dim=1)
    if not torch.isfinite(control).all() or control[:, 1].min() < -1e-10:
        raise ValueError("Invalid general-prompt comparison")
    control[:, 1].clamp_min_(0)
    return control.cpu().numpy()
