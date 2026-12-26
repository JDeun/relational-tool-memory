"""R9207. Qwen single-span retrieval at the final query position."""

import sys
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter

import numpy as np
import qwen35_checkpoint as q
import rtm_repair_memodayspan_data as d
import torch
from rtm_repair_memodaylater_layer import prompt
from rtm_repair_memodaypacked_layer import GENERAL
from rtm_repair_memodayspan_layer import SpanMemory, summarize, write


class End(Exception):
    """Finished block seventeen."""


def through(net, tokens):
    block = net.model.language_model.layers[16]
    got = []

    def take(module, args):
        got.append(args[0])

    def done(module, args, out):
        got.append(out)
        raise End

    with ExitStack() as stack:
        stack.enter_context(block.register_forward_pre_hook(take))
        stack.enter_context(
            block.post_attention_layernorm.register_forward_pre_hook(take)
        )
        stack.enter_context(block.register_forward_hook(done))
        try:
            net(input_ids=tokens, use_cache=False, logits_to_keep=1)
        except End:
            pass
    if len(got) != 3:
        raise ValueError("Unexpected Qwen block")
    return got


def probes(net, tok, mem):
    block = net.model.language_model.layers[16]

    def run(ids):
        return net(input_ids=ids, use_cache=False, logits_to_keep=1).logits[0, -1]

    out = []
    for text, _, _ in GENERAL:
        ids = torch.tensor([tok(text, add_special_tokens=True).input_ids])
        base = run(ids)
        with write(block, mem):
            now = run(ids)
        out.append(torch.stack([(base - now).abs().max(), base.argmax(), now.argmax()]))
    return torch.stack(out).numpy()


@torch.no_grad()
def capture(net, tok, training):
    block = net.model.language_model.layers[16]
    bank = d.prev.read(9192) if training else d.read(9206)
    source = d.experience()
    mem = SpanMemory()
    directions = []
    for right in source["right"]:
        mem.update(torch.from_numpy(source["left"]), torch.from_numpy(right))
        directions.append(mem.relation.numpy().copy())
    keys = ("a", "b", "x", "z16", "z17")
    result = {k: np.empty((64, 4, 1024), np.float32) for k in keys}
    result.update(
        direction=np.stack(directions),
        positions=np.empty((64, 4, 3), int),
        h=np.empty((2, 64, 4, 1024), np.float32),
        errors=np.empty(32),
        seconds=np.empty(32),
        check=np.empty((2, 2)),
    )
    prefix = "train_" if training else ""

    def finish(x):
        return x + block.mlp(block.post_attention_layernorm(x))

    for i in range(32):
        start = perf_counter()
        sl = slice(2 * i, 2 * i + 2)
        entries = [
            prompt(tok, j, bank[prefix + "questions"][j], reports)
            for j in (2 * i, 2 * i + 1)
            for reports in bank[prefix + "reports"][j]
        ]
        lines = [p + s for p, s, _, _ in entries]
        width = max(map(len, lines))
        tokens = torch.tensor(
            [line + [line[-1]] * (width - len(line)) for line in lines]
        )
        pos = torch.tensor([[a, b, len(p) + len(s) - 1] for p, s, a, b in entries])
        row = torch.arange(len(entries))
        col = pos[:, 2]
        slots = torch.arange(2 * i, 2 * i + 2).repeat_interleave(4)
        result["positions"][sl] = pos.reshape(2, 4, 3).numpy()
        pre, attn, post = through(net, tokens)
        a, b, x = summarize(attn, pos)
        z16, z17 = pre[row, col], post[row, col]
        for k, val in zip(keys, (a, b, x, z16, z17), strict=True):
            result[k][sl] = val.reshape(2, 4, 1024).numpy()
        result["errors"][i] = (finish(x) - z17).abs().max().item()
        for j, sign in enumerate((1, -1)):
            tenant = (mem.relation[0, slots] != sign).long()
            delta = mem.delta(a, b, x, slots, tenant)
            branch = finish(x + delta)
            result["h"][j, sl] = branch.reshape(2, 4, 1024).numpy()
            if i == 0:
                with write(block, mem, pos, slots, tenant):
                    _, _, direct = through(net, tokens)
                diff = (direct - post).abs()
                diff[row, col] = 0
                result["check"][j] = [
                    (direct[row, col] - branch).abs().max().item(),
                    diff.max().item(),
                ]
        result["seconds"][i] = perf_counter() - start
        if i == 0 or i % 4 == 3:
            print(
                "Train" if training else "Test",
                i + 1,
                round(result["seconds"][: i + 1].sum(), 1),
                "s",
                result["errors"][: i + 1].max(),
                result["check"].max(),
                flush=True,
            )
    if not training:
        result["general"] = probes(net, tok, mem)
    return result


def main(path, dest, training=True):
    n = 9207 if training else 9209
    out = dest / d.file(n, "train" if training else "qwen").name
    if out.exists() or out.with_suffix(".npz").exists():
        raise FileExistsError(out)
    if not training:
        d.read(9208)
    torch.set_num_threads(4)
    net, tok = q.load_checkpoint(path)
    versions = [p._version for p in net.parameters()]
    results = capture(net, tok, training)
    if versions != [p._version for p in net.parameters()] or not all(
        np.isfinite(x).all() for x in results.values()
    ):
        raise ValueError("Changed model or invalid states")
    d.io.save(
        out,
        {
            "run": n,
            "registration": d.REG,
            "sources": [d.PINS[k] for k in ((9192,) if training else (9206, 9208))],
            "revision": q.REVISION,
            "device": "cpu",
            "threads": 4,
            "torch": str(torch.__version__),
            "layout": "Span means a and b, question x before MLP, unmodified z16 and z17, chosen outputs h for both sources. End positions A, B, answer. Errors on replay, first-group sign check (answer and other positions). Seconds include both signs and diagnostics.",
        },
        results,
    )


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
