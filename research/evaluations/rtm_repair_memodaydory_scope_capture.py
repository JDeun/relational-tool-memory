"""Private SCOPE capture on the checkpoint-pinned CPU worker."""

import json

import rtm_repair_memodaydory_scope_native as native
import torch
from rtm_repair_memodaydory_duet_capture import load_native


def _encode(tok, text):
    if type(text) is not str:
        raise ValueError("Expected a text segment")
    ids = tok.encode(text, add_special_tokens=False).ids
    if not ids:
        raise ValueError("Empty tokenized segment")
    return ids


def _segments(tok, rows):
    ids, slots, queries = [], [], []
    for parts in rows:
        if type(parts) is not list or len(parts) != 3:
            raise ValueError("Expected two marker segments and one suffix")
        first, second, suffix = (_encode(tok, text) for text in parts)
        if len(suffix) < 3:
            raise ValueError("Expected at least three tokens in the suffix")
        sequence = [1] + first + second + suffix
        ids.append(sequence)
        # BOS occupies position zero, so len(first) is its last token index.
        slots.append([len(first), len(first) + len(second)])
        queries.append([len(sequence) - j for j in (3, 2, 1)])
    return _pad(ids), torch.tensor(slots), torch.tensor(queries)


def _pad(ids):
    lengths = torch.tensor([len(row) for row in ids])
    batch = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor(row, dtype=torch.long) for row in ids], batch_first=True
    )
    return batch, lengths


def _prefix(net, batch):
    h = torch.nn.functional.embedding(batch, net.w["model.embed_tokens.weight"])
    for j in range(5):
        h = net.layer(h, j)
    if (
        h.device.type != "cpu"
        or h.dtype != torch.float32
        or not torch.isfinite(h).all()
    ):
        raise ValueError("Expected finite FP32 CPU states after layer 4")
    return h


def _route(net, h, slots=None, queries=None):
    if slots is None and queries is None:
        # Without a memory request leave every head and position untouched.
        # Use the full output projection and residual, bypassing sparse selection.
        x = net.norm(h) * net.w["model.layers.5.norm.weight"]
        return h + net.mix(x, "model.layers.5.mixer.", "full_attention")
    return native.prepare(net, h, slots, queries)


def _general(net, tok, texts):
    batch, lengths = _pad([[1] + _encode(tok, text) for text in texts])
    h = _prefix(net, batch)
    bypass = _route(net, h)
    full = net.layer(h, 5)
    if not torch.isfinite(full).all() or not torch.isfinite(bypass).all():
        raise ValueError("Nonfinite general control")
    return torch.tensor(
        [
            torch.equal(bypass[i, :n], full[i, :n])
            for i, n in enumerate(lengths.tolist())
        ],
        dtype=torch.bool,
    )


@torch.no_grad()
def capture(src, dest, save):
    """Capture all task prompts with a common padded width. The worker sets CPU threads."""
    from tokenizers import Tokenizer

    prompts = json.loads((src / "prompts.json").read_text())
    if (
        type(prompts) is not dict
        or prompts.keys() != {"segments", "general"}
        or type(prompts["segments"]) is not list
        or len(prompts["segments"]) != 192
        or type(prompts["general"]) is not list
        or len(prompts["general"]) != 8
    ):
        raise ValueError("Expected 192 segmented prompts and eight general controls")
    path = dest.parent / "checkpoint"
    net = load_native(path, prefill=True)
    tok = Tokenizer.from_file(str(path / "tokenizer.json"))
    (batch, lengths), slots, queries = _segments(tok, prompts["segments"])
    chunks = []
    for i in range(0, len(batch), 8):
        h = _prefix(net, batch[i : i + 8])
        chunks.append(_route(net, h, slots[i : i + 8], queries[i : i + 8]))
        print("completed batch", i // 8, flush=True)
    arrays = {key: torch.cat([c[key] for c in chunks]).numpy() for key in chunks[0]}
    arrays["lengths"] = lengths.numpy()
    arrays["generalIdentity"] = _general(net, tok, prompts["general"]).numpy()
    save(dest, "capture", src, ["prompts.json"], arrays)
