"""Stream the same frozen GGUF, replaying only the end token after layer 20."""

import sys

import numpy as np
import rtm_qwen3_stream as stream
import torch
from rtm_bfcl_bridge import ARMS, branch, transport

DEPTH = 20


def block_step(block, rotary, x, pos, mask):
    return block(
        x, position_embeddings=rotary(x, pos), attention_mask=mask, position_ids=pos
    )


def step(block, rotary, x, ends, variants=None):
    if variants is None:
        pos = torch.arange(x.size(1))[None]
        mask = None
        v = 0
    else:
        v = variants.size(1)
        x, pos, mask = branch(x, ends, variants)
    y = block_step(block, rotary, x, pos, mask)
    if v:
        return y[:, :-v], y[:, -v:]
    return y, None


def gather(parts, n, width):
    result = torch.empty(n, width)
    for indices, ends, x in parts:
        result[indices] = x[torch.arange(len(indices)), ends]
    return result


@torch.no_grad()
def run(tag, entries, texts, paired):
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    cfg, tok, tensors = stream.load(tag)
    n = len(texts)
    parts, lengths = stream.prefix_batches(tok, tensors, texts, 8)
    rotary = stream.Qwen3RotaryEmbedding(cfg)
    head = stream.weight(tensors["output.weight"], np.arange(32, 36))
    norm = stream.weight(tensors["output_norm.weight"])
    variants = None
    for layer_id in range(cfg.num_hidden_layers):
        block = stream.block(cfg, tensors, layer_id)
        for j, (ids, ends, x) in enumerate(parts):
            y, extra = step(
                block, rotary, x, ends, None if variants is None else variants[ids]
            )
            parts[j] = (ids, ends, y)
            if extra is not None:
                variants[ids] = extra
        if layer_id + 1 == DEPTH:
            middle = gather(parts, n, cfg.hidden_size)
            if paired:
                variants = transport(middle, entries, head, norm)
        if (layer_id + 1) % 4 == 0:
            print(
                f"finished {layer_id + 1}/{cfg.num_hidden_layers}",
                file=sys.stderr,
                flush=True,
            )
        del block
    default = gather(parts, n, cfg.hidden_size)
    values = {
        "base": stream.output(default, head, norm),
        "middle": stream.output(middle, head, norm),
    }
    if paired:
        for i, key in enumerate(ARMS):
            values[key] = stream.output(variants[:, i, :], head, norm)
    err = 0.0
    for i, row in enumerate(entries):
        k = len(row["order"])
        row["tokens"] = lengths[i]
        row["scores"] = {key: s[i, :k].tolist() for key, s in values.items()}
        if paired:
            a, b = values["base"][i, :k], values["copy"][i, :k]
            err = max(err, float((a - b).abs().max()))
            assert a.argmax().item() == b.argmax().item()
    assert err < 1e-3
    return {
        "tag": tag,
        "weights": stream.DIGEST[tag],
        "max_copy_error": err,
        "block": DEPTH,
    }
