"""SPAR common frozen prefill, segmented features and noninterference check.

Token intervals use inclusive starts and exclusive stops in the padded
sequence. Position zero is BOS. Neither BOS nor the marker is pooled.
"""

from pathlib import Path

import numpy as np
import torch
from rtm_repair_memodaydory_duet_capture import load_native
from torch.nn import functional as F

_LAYERS = (-1, 0, 2, 4, 5)
_BATCH = 8
_WIDTH = 3072
_BINS = 1024


def _encode(tok, text):
    if type(text) is not str or not text.strip():
        raise ValueError("Expected a nonempty SPAR segment")
    ids = tok.encode(text, add_special_tokens=False).ids
    if not ids or any(type(i) is not int or i < 0 for i in ids):
        raise ValueError("Invalid token sequence")
    return ids


def _pack(tok, rows):
    samples = []
    intervals = []
    for parts in rows:
        if type(parts) is not list or len(parts) != 4:
            raise ValueError("Expected marker, notice and two clauses")
        ids = [1] + _encode(tok, parts[0])
        spans = []
        for piece in parts[1:]:
            start = len(ids)
            ids.extend(_encode(tok, piece))
            spans.append((start, len(ids)))
        samples.append(torch.tensor(ids, dtype=torch.long))
        intervals.append(spans)
    lengths = torch.tensor([len(x) for x in samples], dtype=torch.long)
    return (
        torch.nn.utils.rnn.pad_sequence(samples, batch_first=True),
        intervals,
        lengths,
    )


def _histogram(batch, spans):
    bag = torch.empty((len(batch), 3, _BINS), dtype=torch.float32)
    for i, sections in enumerate(spans):
        for j, (start, stop) in enumerate(sections):
            ids = batch[i, start:stop].remainder(_BINS)
            bag[i, j] = torch.bincount(ids, minlength=_BINS)
    return bag


def _summarize(hidden, spans):
    pooled = []
    for row, sections in zip(hidden, spans, strict=True):
        values = []
        for start, stop in sections:
            if not 1 <= start < stop <= len(row):
                raise ValueError("Invalid token interval")
            values.append(torch.cat((row[start:stop].mean(0), row[stop - 1])))
        pooled.append(torch.stack(values))
    return torch.stack(pooled)


def _prefix(net, batch, spans=None):
    hidden = F.embedding(batch, net.w["model.embed_tokens.weight"])
    features = []
    for layer in range(-1, 6):
        if layer >= 0:
            hidden = net.layer(hidden, layer)
        if (
            hidden.device.type != "cpu"
            or hidden.dtype != torch.float32
            or not torch.isfinite(hidden).all()
        ):
            raise ValueError("Expected finite CPU FP32 hidden states")
        if spans is not None and layer in _LAYERS:
            features.append(_summarize(hidden, spans))
    return hidden, torch.stack(features, dim=1) if spans is not None else None


def _batch(net, tok, rows):
    batch, spans, lengths = _pack(tok, rows)
    _, text = _prefix(net, batch, spans)
    return text, _histogram(batch, spans), lengths


def _bypass(net, tok, texts):
    # Each general prompt stays intact. Exercise the same pooling code with
    # a single span from its first content token through its final token.
    samples = [torch.tensor([1] + _encode(tok, s), dtype=torch.long) for s in texts]
    batch = torch.nn.utils.rnn.pad_sequence(samples, batch_first=True)
    spans = [[(1, len(x))] for x in samples]
    baseline, _ = _prefix(net, batch)
    measured, features = _prefix(net, batch, spans)
    if not torch.isfinite(features).all():
        raise ValueError("Nonfinite general summary")
    return torch.tensor(
        [
            torch.equal(a[: len(x)].view(torch.int32), b[: len(x)].view(torch.int32))
            for a, b, x in zip(baseline, measured, samples, strict=True)
        ],
        dtype=torch.bool,
    )


@torch.inference_mode()
def capture(checkpoint: Path, prompts: dict):
    if (
        type(prompts) is not dict
        or set(prompts) != {"segments", "general"}
        or type(prompts["segments"]) is not list
        or len(prompts["segments"]) != 512
        or type(prompts["general"]) is not list
        or len(prompts["general"]) != 8
    ):
        raise ValueError("Expected 512 SPAR inputs and eight general controls")
    from tokenizers import Tokenizer

    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    net = load_native(checkpoint, prefill=True)
    if net.w["model.embed_tokens.weight"].shape[1] != _WIDTH:
        raise ValueError("Wrong checkpoint width")
    tok = Tokenizer.from_file(str(checkpoint / "tokenizer.json"))
    outputs = {
        "text": np.empty((512, len(_LAYERS), 3, 2 * _WIDTH), dtype=np.float32),
        "bag": np.empty((512, 3, _BINS), dtype=np.float32),
        "lengths": np.empty(512, dtype=np.int64),
    }
    for i in range(64):
        rows = slice(_BATCH * i, _BATCH * (i + 1))
        text, bag, lengths = _batch(net, tok, prompts["segments"][rows])
        for name, tensor in (("text", text), ("bag", bag), ("lengths", lengths)):
            if (
                tensor.shape != outputs[name][rows].shape
                or not torch.isfinite(tensor).all()
            ):
                raise ValueError("Invalid SPAR feature batch")
            outputs[name][rows] = tensor.numpy()
        print("completed batch", i, flush=True)
    outputs["bypass"] = _bypass(net, tok, prompts["general"]).numpy()
    return outputs
