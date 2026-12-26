"""Private FP32 CPU prefill and layer 7 state capture for FERRY."""

import json

import rtm_repair_memodaydory_ferry_native as native
import torch
from rtm_repair_memodaydory_duet_capture import load_native


def _load(path):
    from safetensors import safe_open

    # Verify the checkpoint once, including the shards used by layers 6 and 7.
    net = load_native(path, prefill=True)
    if net.start <= 7 or net.c["layer_types"][7] != "linear_attention":
        raise ValueError("Expected pre-loop linear attention at layer 7")
    mapping = json.loads((path / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    needed = {
        k: v
        for k, v in mapping.items()
        if k.startswith(("model.layers.6.", "model.layers.7."))
    }
    for shard in sorted(set(needed.values())):
        with safe_open(path / shard, framework="pt", device="cpu") as f:
            for key, name in needed.items():
                if name == shard:
                    net.w[key] = f.get_tensor(key).float()
    return net


def _encode(tok, text):
    if type(text) is not str:
        raise ValueError("Expected a string")
    ids = tok.encode(text, add_special_tokens=False).ids
    if not ids:
        raise ValueError("Empty tokenized segment")
    return ids


def _pad(ids):
    batch = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor(row, dtype=torch.long) for row in ids], batch_first=True
    )
    return batch, torch.tensor([len(row) for row in ids])


def _segments(tok, rows):
    ids, stops = [], []
    for pair in rows:
        if type(pair) is not list or len(pair) != 2:
            raise ValueError("Expected question text and a separate tail")
        text, tail = (_encode(tok, s) for s in pair)
        if len(tail) < 4:
            raise ValueError("Expected at least four tail tokens")
        ids.append([1] + text + tail)
        stops.append(len(text))
    batch, lengths = _pad(ids)
    return batch, lengths, torch.tensor(stops)


def _prefix(net, batch):
    h = torch.nn.functional.embedding(batch, net.w["model.embed_tokens.weight"])
    for j in range(6):
        h = net.layer(h, j)
    h6 = net.layer(h, 6)
    for state in (h, h6):
        if (
            state.device.type != "cpu"
            or state.dtype != torch.float32
            or not torch.isfinite(state).all()
        ):
            raise ValueError("Expected finite FP32 CPU states")
    return h, h6


def _text(h5, h6, stops):
    # Slice before reducing. Neither the leading BOS nor the appended tail
    # participates, even when the padded width varies across captures.
    return torch.stack(
        [
            torch.stack((a[1 : s + 1].mean(0), a[s], b[1 : s + 1].mean(0), b[s]))
            for a, b, s in zip(h5, h6, stops.tolist(), strict=True)
        ]
    )


def _route(net, h, stops=None, ends=None):
    if stops is None and ends is None:
        # No adapter request. Apply the ordinary full multi-head pathway.
        x = net.norm(h) * net.w["model.layers.7.norm.weight"]
        return h + net.mix(x, "model.layers.7.mixer.", "linear_attention")
    return native.prepare(net, h, stops, ends)


def _general(net, tok, texts):
    batch, lengths = _pad([[1] + _encode(tok, s) for s in texts])
    _, h = _prefix(net, batch)
    bypass = _route(net, h)
    full = net.layer(h, 7)
    if not torch.isfinite(bypass).all() or not torch.isfinite(full).all():
        raise ValueError("Nonfinite general control")
    return torch.tensor(
        [
            torch.equal(a[:n], b[:n])
            for a, b, n in zip(bypass, full, lengths.tolist(), strict=True)
        ],
        dtype=torch.bool,
    )


@torch.no_grad()
def capture(src, dest, save):
    """Use globally padded task batches and a separate general bypass check."""
    from tokenizers import Tokenizer

    prompts = json.loads((src / "prompts.json").read_text())
    if (
        type(prompts) is not dict
        or prompts.keys() != {"segments", "general"}
        or type(prompts["segments"]) is not list
        or len(prompts["segments"]) != 96
        or type(prompts["general"]) is not list
        or len(prompts["general"]) != 8
    ):
        raise ValueError("Expected 96 segmented prompts and eight general controls")
    path = dest.parent / "checkpoint"
    net = _load(path)
    tok = Tokenizer.from_file(str(path / "tokenizer.json"))
    batch, lengths, stops = _segments(tok, prompts["segments"])
    chunks = []
    for i in range(0, len(batch), 8):
        rows = slice(i, i + 8)
        h5, h6 = _prefix(net, batch[rows])
        data = _route(net, h6, stops[rows], lengths[rows] - 1)
        data["text"] = _text(h5, h6, stops[rows])
        chunks.append(data)
        print("completed batch", i // 8, flush=True)
    arrays = {k: torch.cat([c[k] for c in chunks]).numpy() for k in chunks[0]}
    arrays["lengths"] = lengths.numpy()
    arrays["generalIdentity"] = _general(net, tok, prompts["general"]).numpy()
    save(dest, "capture", src, ["prompts.json"], arrays)
