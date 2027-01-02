"""R5839/40. Capture frozen release context and independent memory records."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_failure_log_read as read
import torch

REG = "09f53ac5be48e3000a3f4b282342b67e05497977"
SOURCE = "2f73b9ea50d1631328fc79441018a7904d9c5ea1052d0836ffc43eea5d4603ab"
RUN = {"qwen": 5839, "gemma": 5840}
io = read.io


@torch.no_grad()
def capture(model, tok, x, name):
    prompts = x["prompts"]
    record_meta, records = read.read(model, tok, x["records"])
    text = model.model.language_model
    block = text.layers[-1]
    residuals = []
    gates = []
    order = np.concatenate([indices for indices, _ in read.batches(tok, prompts)])
    np.testing.assert_array_equal(np.sort(order), np.arange(len(prompts)))

    def residual(module, args):
        residuals.append(args[0][:, -1].detach().clone())

    def gate(module, args, kwargs):
        if name == "gemma" and block.hidden_size_per_layer_input:
            g = args[1] if len(args) > 1 else kwargs["per_layer_input"]
            gates.append(g[:, -1].detach().clone())

    norm = (
        block.pre_feedforward_layernorm
        if name == "gemma"
        else block.post_attention_layernorm
    )
    with (
        norm.register_forward_pre_hook(residual),
        block.register_forward_pre_hook(gate, with_kwargs=True),
    ):
        meta, questions = read.read(model, tok, prompts)
    inverse = np.argsort(order)
    r = torch.cat(residuals)[inverse]
    g = torch.cat(gates)[inverse] if gates else torch.empty(len(order), 0)
    error = float(np.max(abs(norm(r).numpy() - questions["mlpInput"])))
    if not np.isfinite(error) or error > 1e-3:
        raise ArithmeticError(f"Residual replay failed {error}")
    if meta["tokenIds"] != record_meta["tokenIds"]:
        raise ArithmeticError("Changed answer alphabet")
    return (
        {"question": meta, "records": record_meta, "residualError": error},
        {
            **questions,
            "residual": r.numpy(),
            "gate": g.numpy(),
            **{"record_" + k: v for k, v in records.items()},
        },
    )


def run(name, model, data, out):
    torch.set_num_threads(4)
    x = io.load(data, SOURCE)
    if set(x) != {"prompts", "records", "devNotes", "ids"} or x["ids"].shape != (
        224,
        3,
    ):
        raise ValueError("Incorrect or unblinded input")
    out.mkdir(parents=True, exist_ok=True)
    dest = out / f"rtm-autoresearch-{RUN[name]}-context-read-{name}.json"
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    frozen, tok, revision, mapped = read.reader(name, model, out)
    if frozen.training or any(p.requires_grad for p in frozen.parameters()):
        raise ValueError("Backbone must be frozen")
    before = read.ordinary(frozen, tok)
    start = perf_counter()
    meta, arrays = capture(frozen, tok, x, name)
    seconds = perf_counter() - start
    after = read.ordinary(frozen, tok)
    if (
        before.shape[0] != 6
        or not before.isfinite().all()
        or not torch.equal(before, after)
    ):
        raise ArithmeticError("Ordinary logits changed")
    io.save(
        dest,
        {
            "run": RUN[name],
            "name": name,
            "revision": revision,
            "mapped": mapped,
            "registration": REG,
            "source": SOURCE,
            "ordinary": [6, 0],
            "seconds": seconds,
            "axes": "question rows in shuffled prompt order; record_ prefix for independently encoded records; residual and gate are pre-MLP residual and Gemma per-layer input",
            **meta,
        },
        arrays,
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=RUN)
    for key in ("model", "data", "out"):
        parser.add_argument(key, type=Path)
    run(**vars(parser.parse_args()))
