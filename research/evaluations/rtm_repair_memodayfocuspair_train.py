"""R9268. Isolate question-report interpretations before a shared gate and selected value."""

import sys
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter

import numpy as np
import qwen35_checkpoint as q
import rtm_repair_memodayfocuspair_data as d
import torch
from rtm_repair_memodaygate_layer import GateMemory
from rtm_repair_memodaypacked_layer import GENERAL
from rtm_repair_memodayspan_train import through


def inputs(tok, bank, prefix, start):
    rows = []
    for j in range(start, start + 4):
        question = bank[prefix + "questions"][j]
        for report in bank[prefix + "reports"][j]:
            text = (
                f"질문: {question}\n보고: {report}\n답:"
                if j % 2
                else f"Question: {question}\nReport: {report}\nAnswer:"
            )
            rows.append(tok(text, add_special_tokens=True).input_ids)
    end = torch.tensor([len(t) - 1 for t in rows])
    width = max(map(len, rows))
    return torch.tensor([t + [t[-1]] * (width - len(t)) for t in rows]), end


def indices(index):
    return (torch.arange(4)[:, None, None] * 4 + index.long()).reshape(16, 2).T


def anchors(index):
    # Orient the four edges as a cycle for a one-to-one write destination.
    # This affects only the location, never the memory-selected direction.
    a, b = indices(index)
    following = torch.tensor([1, 3, 0, 2])
    rows = torch.where(following[a % 4] == b % 4, a, b)
    if not torch.equal(rows.sort().values, torch.arange(16)):
        raise ValueError("Repeated destination")
    return rows


@contextmanager
def route(block, mem, data=None):
    # Each requested pair identifies its two source rows; only their answer
    # positions may participate. Other examples in a batch are inaccessible.
    if data is None:
        yield
        return
    end, index, slots, tenant = data
    a, b = indices(index)
    rows = anchors(index)
    col = end[rows]
    state = []

    def remember(module, args):
        x = args[0][torch.arange(len(end)), end]
        s = mem.pick(x[a], x[b], slots, tenant)
        state.append((s, (x[a] + x[b]) * 0.5, x[rows]))

    def replace(value):
        def hook(module, args):
            z = args[0].clone()
            z[rows, col] = block.post_attention_layernorm.forward(state[0][value])
            return (z,)

        return hook

    def residual(module, args, out):
        selected, _, original = state[0]
        result = out.clone()
        result[rows, col] += selected - original
        return result

    with (
        block.post_attention_layernorm.register_forward_pre_hook(remember),
        block.mlp.gate_proj.register_forward_pre_hook(replace(1)),
        block.mlp.up_proj.register_forward_pre_hook(replace(0)),
        block.mlp.register_forward_hook(residual),
    ):
        yield
    if len(state) != 1:
        raise ValueError("Expected one shared question gate")


def general(net, tok, mem):
    block = net.model.language_model.layers[16]

    def run(ids):
        return net(
            input_ids=ids.to(next(net.parameters()).device),
            use_cache=False,
            logits_to_keep=1,
        ).logits[0, -1]

    rows = []
    for text, _, _ in GENERAL:
        ids = torch.tensor([tok(text, add_special_tokens=True).input_ids])
        before = run(ids)
        with route(block, mem):
            after = run(ids)
        rows.append(
            torch.stack([(before - after).abs().max(), before.argmax(), after.argmax()])
        )
    return torch.stack(rows).cpu().numpy()


@torch.no_grad()
def capture(net, tok, bank, training):
    prefix = "train_" if training else ""
    block = net.model.language_model.layers[16]
    norm, mlp = block.post_attention_layernorm, block.mlp
    mem = GateMemory()
    signs = []
    for right in bank["right"]:
        mem.update(torch.from_numpy(bank["left"]), torch.from_numpy(right))
        signs.append(mem.relation.numpy().copy())
    device = next(net.parameters()).device
    mem.to(device)
    out = {k: np.empty((2, 64, 4, 1024), np.float32) for k in ("x", "z", "h")}
    out.update(
        off=np.empty((64, 4, 1024), np.float32),
        direction=np.stack(signs),
        errors=np.empty((16, 2)),
        check=np.empty((2, 2)),
        positions=np.empty((64, 4), np.int64),
    )
    start = perf_counter()
    for i in range(16):
        sl = slice(4 * i, 4 * i + 4)
        tokens, end = inputs(tok, bank, prefix, 4 * i)
        index = torch.from_numpy(bank[prefix + "index"][sl])
        tokens = tokens.to(device)
        _, attn, post = through(net, tokens)
        rows = torch.arange(16)
        lookup = indices(index)
        x, z = attn[rows, end][lookup], post[rows, end][lookup]
        m = (x[0] + x[1]) * 0.5
        g = mlp.act_fn(mlp.gate_proj(norm(m)))
        u = mlp.up_proj(norm(x))
        h = x + mlp.down_proj(g * u)
        off = m + mlp(norm(m))
        out["positions"][sl] = end.reshape(4, 4).numpy()
        out["errors"][i] = [
            (x + mlp(norm(x)) - z).abs().max().item(),
            ((h[0] + h[1]) * 0.5 - (m + mlp.down_proj(g * ((u[0] + u[1]) * 0.5))))
            .abs()
            .max()
            .item(),
        ]
        out["off"][sl] = off.reshape(4, 4, -1).cpu().numpy()
        for k, arr in (("x", x), ("z", z), ("h", h)):
            out[k][:, sl] = arr.reshape(2, 4, 4, -1).cpu().numpy()
        if i == 0:
            slots = torch.arange(4, device=device).repeat_interleave(4)
            for j, sign in enumerate((1, -1)):
                tenant = (mem.relation[0, slots] != sign).long()
                with route(block, mem, (end, index, slots, tenant)):
                    _, _, actual = through(net, tokens)
                diff = (actual - post).abs()
                diff[rows, end] = 0
                out["check"][j] = [
                    (actual[anchors(index), end[anchors(index)]] - h[j])
                    .abs()
                    .max()
                    .item(),
                    diff.max().item(),
                ]
        if i % 4 == 3:
            print(
                "Train" if training else "Test",
                i + 1,
                round(perf_counter() - start, 1),
                "s",
                flush=True,
            )
    if not training:
        out["general"] = general(net, tok, mem)
    return out


def main(path, dest, training=True):
    stage = 9268 if training else 9270
    out = dest / d.file(stage, "train" if training else "qwen").name
    if out.exists() or out.with_suffix(".npz").exists():
        raise FileExistsError(out)
    if not training:
        d.read(9269)
    torch.set_num_threads(4)
    net, tok = q.load_checkpoint(path)
    versions = [p._version for p in net.parameters()]
    raw = capture(net, tok, d.read(9267), training)
    if versions != [p._version for p in net.parameters()] or not all(
        np.isfinite(v).all() for v in raw.values()
    ):
        raise ValueError("Mutated weights or invalid states")
    d.io.save(
        out,
        {
            "run": stage,
            "registration": d.REG,
            "sources": [d.PINS[k] for k in ((9267,) if training else (9267, 9269))],
            "revision": q.REVISION,
            "torch": str(torch.__version__),
            "device": "cpu",
            "threads": 4,
            "layout": "Independent question/report prompts. Selected residual and selected MLP value, gate shared with the paired report. Original and mean identity errors by context; both signs checked in full first batch. Positions in unique report order.",
        },
        raw,
    )


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
