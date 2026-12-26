"""Check both Dory2 implementations against the pinned NVIDIA NeMo CPU fixture."""

import hashlib
import io
import json
from pathlib import Path

import numpy as np
import torch
from rtm_repair_memodaydory_model import Dory, parallel, recurrent

SHA256 = {
    "reference.json": "54e7bfd8041dede0869afac773c234c8da983ef192deb4eda213cff01b8690e0",
    "reference.npz": "2095c994fa7eab05f1060454fa1bc8fdb3eccc9730d69fb4de3d80fb29747039",
}


def _read(root, name):
    payload = (root / name).read_bytes()
    if hashlib.sha256(payload).hexdigest() != SHA256[name]:
        raise ValueError(f"Unexpected Dory2 fixture SHA-256 for {name}")
    return payload


def _error(value, target, key):
    # The generator computes in double but archives both logits and gradients
    # as single precision. Keep the computation in double for the comparison.
    actual = value.detach()
    expected = torch.from_numpy(target).double()
    torch.testing.assert_close(
        actual, expected, rtol=1e-7, atol=1e-9, msg=lambda text: f"{key}: {text}"
    )
    return (actual - expected).abs().max().item()


@torch.enable_grad()
def verify(path):
    """Return maximum absolute errors per backend and loop count, on CPU."""
    root = Path(path)
    meta = json.loads(_read(root, "reference.json"))
    with np.load(io.BytesIO(_read(root, "reference.npz")), allow_pickle=False) as data:
        arrays = dict(data)
    names = meta["gradients"]
    weights = {
        key.removeprefix("weight/"): torch.from_numpy(value).double()
        for key, value in arrays.items()
        if key.startswith("weight/")
    }
    params = tuple(weights[key].requires_grad_() for key in names)
    lengths = meta["lengths"]
    tokens = torch.from_numpy(arrays["input_ids"]).split(lengths)
    ids = torch.nn.utils.rnn.pad_sequence(tokens, batch_first=True)
    cotangent = torch.from_numpy(arrays["cotangent"]).double()
    metrics = {}
    for backend in (parallel, recurrent):
        model = Dory(meta["config"], weights, backend)
        for loops in meta["loop_counts"]:
            tag = f"{backend.__name__}_{loops}"
            output = model.logits(ids, loops)
            logits = torch.cat(
                [row[:n] for row, n in zip(output, lengths, strict=True)]
            )
            metrics[f"{tag}_logits"] = _error(logits, arrays[f"logits/{loops}"], tag)
            grads = torch.autograd.grad(logits, params, grad_outputs=cotangent)
            metrics[f"{tag}_gradients"] = max(
                _error(grad, arrays[f"grad/{loops}/{name}"], f"{tag}/{name}")
                for name, grad in zip(names, grads, strict=True)
            )
    return metrics
