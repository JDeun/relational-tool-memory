"""R6620/21. Capture both roles and pre-choice instruction spans."""

import json
import sys
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_repair_scope_capture as cap
import torch
from rtm_prefix_locks import PINS

REG = "dae5a177e99a22ffad4201a65bff780cef6c83ec"
MODELS = {"qwen": 6620, "gemma": 6621}
io = cap.io


def path(root, n, label):
    return root / f"rtm-autoresearch-{n}-prefix-repair-span-{label}.json"


def offsets(tok, prompts):
    lengths = []
    for prompt in prompts:
        s = prompt.removesuffix("\n")
        head, sep, line = s.rpartition("\n")
        ids = tok(str(prompt), return_tensors="pt").input_ids[0]
        start = 0
        if sep:
            before = tok(str(head + "\n"), return_tensors="pt").input_ids[0]
            for left, right in zip(ids, before, strict=False):
                if left != right:
                    break
                start += 1
        if len(ids) - start < 2 or not line:
            raise ValueError("Question span")
        lengths.append((len(ids), len(ids) - start))
    return np.asarray(lengths)


@torch.no_grad()
def gemma_spans(net, tok, name, prompts):
    layers = net.model.language_model.layers
    lengths = offsets(tok, prompts)
    rows = {"lengths": lengths}
    visited = []

    def read_batch(ix, tokens):
        cache = {}

        def take(label):
            def save(module, args):
                cache[label] = args[0].clone()

            return save

        with (
            layers[2 * len(layers) // 3].register_forward_pre_hook(take("middle")),
            layers[-1].mlp.register_forward_pre_hook(take("mlpInput")),
        ):
            # Keep all token states after Gemma starts sharing keys and values.
            net.model.language_model(
                input_ids=tokens, use_cache=False, logits_to_keep=0
            )
        if set(cache) != {"middle", "mlpInput"}:
            raise ValueError("Missing hook")
        for label, state in cache.items():
            if state.ndim != 3 or state.shape[:2] != tokens.shape:
                raise ValueError(f"{label} {state.shape} vs {tokens.shape}")
            for j, i in enumerate(ix):
                if lengths[i, 0] != len(tokens[j]):
                    raise ValueError("Token length mismatch")
                x = state[j, -lengths[i, 1] :].float()
                mid = len(x) // 2
                for feature, vec in (
                    ("last", x[-1]),
                    ("mean", x.mean(0)),
                    ("diff", x[mid:].mean(0) - x[:mid].mean(0)),
                ):
                    key = label + "_" + feature
                    if key not in rows:
                        rows[key] = np.full(
                            (len(prompts), len(vec)), np.nan, dtype=np.float32
                        )
                    rows[key][i] = vec.numpy()

    for number, (ix, tokens) in enumerate(cap.read.batches(tok, prompts)):
        read_batch(ix, tokens)
        visited.extend(ix)
        if number % 10 == 0:
            print("prefix", len(visited), "/", len(prompts), flush=True)
    np.testing.assert_array_equal(np.sort(visited), np.arange(len(prompts)))
    _, exact = cap.capture(net, tok, name, prompts[:6])
    for k in ("middle", "mlpInput"):
        np.testing.assert_allclose(
            rows[k + "_last"][:6], exact[k], rtol=1e-4, atol=1e-3
        )
    if not all(np.isfinite(v).all() for v in rows.values()):
        raise ValueError("Missing feature")
    return rows


@torch.no_grad()
def qwen_spans(net, tok, name, prompts):
    layers = net.model.language_model.layers
    lengths = offsets(tok, prompts)
    rows = {"lengths": lengths}
    order = list(cap.read.batches(tok, prompts))

    def hook(label):
        it = iter(order)

        def save(module, args):
            ix, tokens = next(it)
            state = args[0]
            if state.shape[:2] != tokens.shape:
                raise ValueError("Shape mismatch")
            for j, i in enumerate(ix):
                x = state[j, -lengths[i, 1] :].float()
                mid = len(x) // 2
                for feature, vec in (
                    ("last", x[-1]),
                    ("mean", x.mean(0)),
                    ("diff", x[mid:].mean(0) - x[:mid].mean(0)),
                ):
                    key = label + "_" + feature
                    if key not in rows:
                        rows[key] = np.full(
                            (len(prompts), len(vec)), np.nan, dtype=np.float32
                        )
                    rows[key][i] = vec.numpy()

        return save

    with ExitStack() as stack:
        stack.enter_context(
            layers[2 * len(layers) // 3].register_forward_pre_hook(hook("middle"))
        )
        stack.enter_context(layers[-1].mlp.register_forward_pre_hook(hook("mlpInput")))
        _, exact = cap.capture(net, tok, name, prompts)
    for k in ("middle", "mlpInput"):
        np.testing.assert_array_equal(rows[k + "_last"], exact[k])
    if not all(np.isfinite(v).all() for v in rows.values()):
        raise ValueError("Missing feature")
    return rows


def run(name, model, root, out):
    torch.set_num_threads(4)
    start = perf_counter()
    n = MODELS[name]
    dest = path(out, n, name)
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    source = path(root, 6619, "data")
    a = io.load(source, PINS[6619])
    if json.loads(source.read_text())["registration"] != REG:
        raise ValueError("Mismatched registration")
    prev = root / f"rtm-autoresearch-{n - 32}-prefix-repair-replica-{name}.json"
    frozen = io.load(prev, PINS[n - 32])
    orig = json.loads(prev.read_text())
    net, tok, rev, mapped = cap.read.reader(name, model, out)
    if (
        net.training
        or any(p.requires_grad for p in net.parameters())
        or rev != orig["revision"]
    ):
        raise ValueError("Wrong revision")
    prompts = np.concatenate([a["current"].ravel(), a["literal"].ravel()])
    if len(set(prompts)) != 192 or len(set(a["prefix"])) != 240:
        raise ValueError("Prompt collision")
    spans = gemma_spans(net, tok, name, a["prefix"]) if name == "gemma" else {}
    meta, v = cap.capture(net, tok, name, prompts)
    if meta["question"] != orig["question"]:
        raise ValueError("Changed vocabulary")
    rows = {k: np.concatenate([x[:96], frozen[k][96:]]) for k, x in v.items()}
    rows.update({"literal_" + k: x[96:] for k, x in v.items()})
    if name == "qwen":
        spans = qwen_spans(net, tok, name, a["prefix"])
    rows.update(spans)
    io.save(
        dest,
        {
            "run": n,
            "registration": REG,
            "sources": [PINS[6619], PINS[n - 32]],
            "revision": rev,
            "name": name,
            "mapped": mapped,
            "seconds": perf_counter() - start,
            **meta,
            "layout": "Paired action and literal reads. Reuse fixed anchors, late questions, neutral and general rows. Pre-choice instruction states cover the suffix after the shared body tokens, including the newline. For single-line questions the entire prompt is pooled.",
        },
        rows,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(x) for x in sys.argv[2:]))
