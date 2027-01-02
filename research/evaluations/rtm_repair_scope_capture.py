"""R6294/95. Read scope and its complement at a common residual depth."""

import sys
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_repair_notice_run as old
import torch
from rtm_prefix_locks import PINS

io = old.io
read = old.capture.read
REG = "f9b555fc7f81399de0fd1f7a642ae83f77165ac7"
MODELS = {"qwen": 6294, "gemma": 6295}


def path(root, n, label):
    return root / f"rtm-autoresearch-{n}-prefix-repair-scope-{label}.json"


@torch.no_grad()
def capture(net, tok, name, prompts, write=None):
    layers = net.model.language_model.layers
    depth = 2 * len(layers) // 3
    last = layers[-1]
    norm = (
        last.pre_feedforward_layernorm
        if name == "gemma"
        else last.post_attention_layernorm
    )
    ids, prefix = read.alternatives(tok)
    softcap = getattr(net.model.language_model.config, "final_logit_softcapping", None)
    data = {}
    batches = []
    for number, (ix, tokens) in enumerate(read.batches(tok, prompts)):
        batch = {}

        def take(key, batch=batch):
            def save(module, args):
                batch[key] = args[0][:, -1].clone()

            return save

        def inject(module, args, ix=ix, batch=batch):
            h = args[0]
            if write is not None:
                h = h.clone()
                h[:, -1] += torch.from_numpy(write[ix]).to(h)
            batch["middle"] = h[:, -1].clone()
            return (h, *args[1:])

        def gate(module, args, kwargs, batch=batch, tokens=tokens):
            if name == "gemma" and last.hidden_size_per_layer_input:
                g = args[1] if len(args) > 1 else kwargs["per_layer_input"]
                batch["gate"] = g[:, -1].clone()
            else:
                batch["gate"] = torch.empty(len(tokens), 0)

        with ExitStack() as stack:
            stack.enter_context(layers[depth].register_forward_pre_hook(inject))
            stack.enter_context(last.register_forward_pre_hook(gate, with_kwargs=True))
            stack.enter_context(norm.register_forward_pre_hook(take("residual")))
            stack.enter_context(last.mlp.register_forward_pre_hook(take("mlpInput")))
            batch["logits"] = (
                net(input_ids=tokens, use_cache=False, logits_to_keep=1)
                .logits[:, -1, ids]
                .clone()
            )
        if set(batch) != set(old.FIELDS) | {"middle"}:
            raise ValueError("Missing activation")
        for k, v in batch.items():
            if not torch.isfinite(v).all():
                raise ArithmeticError(k)
            if k not in data:
                data[k] = np.empty((len(prompts), v.shape[-1]), dtype=np.float32)
            data[k][ix] = v.numpy()
        batches.extend(ix)
        if number % 10 == 0:
            print("read", len(batches), "/", len(prompts), flush=True)
    np.testing.assert_array_equal(np.sort(batches), np.arange(len(prompts)))
    return {
        "depth": depth,
        "blocks": len(layers),
        "question": {"tokenIds": ids, "prefix": prefix, "softcap": softcap},
    }, data


def run(name, model, root, out):
    torch.set_num_threads(4)
    start = perf_counter()
    n = MODELS[name]
    dest = path(out, n, name)
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    a = io.load(path(root, 6293, "data"), PINS[6293])
    if a["train"].shape != (48,) or a["current"].shape != (96, 2, 2):
        raise ValueError("Unexpected split")
    net, tok, revision, mapped = read.reader(name, model, out)
    if net.training or any(p.requires_grad for p in net.parameters()):
        raise ValueError("Expected frozen model")
    prompts = np.concatenate([a[k].ravel() for k in ("current", "past", "ordinary")])
    meta, x = capture(net, tok, name, prompts)
    io.save(
        dest,
        {
            "run": n,
            "name": name,
            "mapped": mapped,
            "seconds": perf_counter() - start,
            "revision": revision,
            "registration": REG,
            "source": PINS[6293],
            **meta,
            "layout": "384 prompt rows (96 x 2 x 2), 96 earlier anchors (12 x 2 x 2 x 2), 48 ordinary rows (24 x 2). Middle taken before zero-based layer depth.",
        },
        x,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(arg) for arg in sys.argv[2:]))
