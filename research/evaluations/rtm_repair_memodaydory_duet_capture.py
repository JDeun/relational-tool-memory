"""Checkpoint-pinned Dory prefill. The private cache stays on the worker."""

import hashlib
import json
import os
import sys
from pathlib import Path

import rtm_regex_alert as io
import rtm_repair_memodaydory_core as core
import torch


def load_native(path, *, prefill):
    from safetensors import safe_open

    for name, digest in core.HASHES.items():
        with (path / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError("Checkpoint mismatch " + name)
    cfg = json.loads((path / "config.json").read_text())
    mapping = json.loads((path / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    prefixes = (
        ("model.embed_tokens.", *(f"model.layers.{j}." for j in range(6)))
        if prefill
        else ("model.layers.6.",)
    )
    needed = {k: v for k, v in mapping.items() if k.startswith(prefixes)}
    weights = {}
    for shard in sorted(set(needed.values())):
        with safe_open(path / shard, framework="pt", device="cpu") as f:
            for key, name in needed.items():
                if name == shard:
                    weights[key] = f.get_tensor(key).float()
    net = core.Dory(cfg, weights)
    if not weights or net.start <= 6 or net.c["layer_types"][6] != "mlp":
        raise ValueError("Wrong layer layout")
    return net


@torch.no_grad()
def hidden(net, ids):
    lengths = torch.tensor([len(row) for row in ids])
    if min(lengths) <= 1 or max(lengths) > 128:
        raise ValueError("Invalid sequence lengths")
    batch = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor(row) for row in ids], batch_first=True
    )
    h = torch.nn.functional.embedding(batch, net.w["model.embed_tokens.weight"])
    for j in range(6):
        h = net.layer(h, j)
    h = h[torch.arange(len(ids)), lengths - 1]
    if not torch.isfinite(h).all():
        raise ArithmeticError("Non-finite cache")
    return h, lengths


def capture(path, src, dest):
    from tokenizers import Tokenizer

    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or any(
        (dest / f"cache.{ext}").exists() for ext in ("npz", "json")
    ):
        raise ValueError("Expected fresh CPU run")
    torch.set_num_threads(6)
    torch.set_num_interop_threads(1)
    net = load_native(path, prefill=True)
    tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
    prompts = json.loads(src.read_text())
    if len(prompts) != 192 or len(set(prompts)) != 192:
        raise ValueError("Wrong prompt panel")
    ids = [[1] + tokenizer.encode(s, add_special_tokens=False).ids for s in prompts]
    states = []
    lengths = []
    for i in range(0, len(ids), 8):
        y, n = hidden(net, ids[i : i + 8])
        states.append(y)
        lengths.append(n)
        print("completed batch", i // 8, flush=True)
    io.save(
        dest / "cache.json",
        {
            "checkpoint": core.REV,
            "prompts": io.sha(src),
            "layer": 5,
            "threads": 6,
            "batchSize": 8,
            "dtype": "float32",
            "timed": False,
        },
        {
            "states": torch.cat(states).reshape(16, 6, 2, -1).numpy(),
            "lengths": torch.cat(lengths).reshape(16, 6, 2).numpy(),
        },
    )


if __name__ == "__main__":
    capture(*map(Path, sys.argv[1:]))
