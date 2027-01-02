"""R9224. Frozen Qwen-gated cross-source reads on cached training states."""

import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import qwen35_checkpoint as q
import rtm_repair_memodaygate_data as d
import torch
from rtm_repair_memodaygate_layer import GateMemory, explicit, intervene, replay
from rtm_repair_memodaylater_layer import prompt
from rtm_repair_memodaypacked_layer import GENERAL
from rtm_repair_memodayspan_layer import summarize
from rtm_repair_memodayspan_train import through


def probes(net, tok, mem):
    block = net.model.language_model.layers[16]

    def run(ids):
        return net(input_ids=ids, use_cache=False, logits_to_keep=1).logits[0, -1]

    out = []
    for text, _, _ in GENERAL:
        ids = torch.tensor([tok(text, add_special_tokens=True).input_ids])
        base = run(ids)
        with intervene(block, mem):
            now = run(ids)
        out.append(torch.stack([(base - now).abs().max(), base.argmax(), now.argmax()]))
    return torch.stack(out).numpy()


def live(net, tok, bank, i):
    entries = [
        prompt(tok, j, bank["questions"][j], pair)
        for j in (2 * i, 2 * i + 1)
        for pair in bank["reports"][j]
    ]
    lines = [p + s for p, s, _, _ in entries]
    width = max(map(len, lines))
    tokens = torch.tensor([line + [line[-1]] * (width - len(line)) for line in lines])
    pos = torch.tensor([[a, b, len(p) + len(s) - 1] for p, s, a, b in entries])
    _, attn, post = through(net, tokens)
    parts = (*summarize(attn, pos), post[torch.arange(8), pos[:, 2]])
    return tokens, pos, post, parts


@torch.no_grad()
def capture(net, tok, training, *, evaluation=None):
    block = net.model.language_model.layers[16]
    if training and evaluation is not None:
        raise ValueError("Cannot inject an evaluation panel into training")
    bank = (
        (d.old.read(9207) if training else d.read(9223))
        if evaluation is None
        else evaluation
    )
    source = d.experience() if training else bank
    mem = GateMemory()
    directions = []
    for right in source["right"]:
        mem.update(torch.from_numpy(source["left"]), torch.from_numpy(right))
        directions.append(mem.relation.numpy().copy())
    keys = ("a", "b", "x", "z17")
    result = {k: np.empty((64, 4, 1024), np.float32) for k in keys}
    result.update(
        {k: np.empty((2, 64, 4, 1024), np.float32) for k in ("h", "swap", "add")}
    )
    result.update(
        direction=np.stack(directions),
        positions=np.empty((64, 4, 3), int),
        errors=np.empty((32, 3)),
        seconds=np.empty(32),
    )
    if not training:
        result["check"] = np.empty((2, 2))

    def finish(x):
        return x + block.mlp(block.post_attention_layernorm(x))

    for i in range(32):
        start = perf_counter()
        sl = slice(2 * i, 2 * i + 2)
        if training:
            pos = torch.from_numpy(bank["positions"][sl].reshape(8, 3))
            parts = tuple(torch.from_numpy(bank[k][sl].reshape(8, 1024)) for k in keys)
        else:
            tokens, pos, post, parts = live(net, tok, bank, i)
        a, b, x, z17 = parts
        slots = torch.arange(2 * i, 2 * i + 2).repeat_interleave(4)
        result["positions"][sl] = pos.reshape(2, 4, 3).numpy()
        for k, v in zip(keys, parts, strict=True):
            result[k][sl] = v.reshape(2, 4, 1024).numpy()
        result["errors"][i, 0] = (finish(x) - z17).abs().max().item()
        for j, sign in enumerate((1, -1)):
            tenant = (mem.relation[0, slots] != sign).long()
            r = mem.pick(a, b, slots, tenant)
            if not torch.equal(r, (a, b)[j]):
                raise ValueError("Wrong source")
            branch = replay(block, x, r)
            result["errors"][i, j + 1] = (
                (explicit(block, x, r) - branch).abs().max().item()
            )
            delta = mem.delta(a, b, x, slots, tenant)
            for k, v in (
                ("h", branch),
                ("swap", explicit(block, x, r, swap=True)),
                ("add", finish(x + delta)),
            ):
                result[k][j, sl] = v.reshape(2, 4, 1024).numpy()
            if not training and i == 0:
                with intervene(block, mem, pos, slots, tenant):
                    _, _, direct = through(net, tokens)
                row, col = torch.arange(len(pos)), pos[:, 2]
                diff = (direct - post).abs()
                diff[row, col] = 0
                result["check"][j] = [
                    (direct[row, col] - branch).abs().max().item(),
                    diff.max().item(),
                ]
        result["seconds"][i] = perf_counter() - start
        if i == 0 or i % 8 == 7:
            print(
                "Train" if training else "Test",
                i + 1,
                round(result["seconds"][: i + 1].sum(), 1),
                "s",
                result["errors"][: i + 1].max(),
                result.get("check", np.zeros(1)).max(),
                flush=True,
            )
    if not training:
        result["general"] = probes(net, tok, mem)
    return result


def main(path, dest, training=True):
    n = 9224 if training else 9226
    out = dest / d.file(n, "train" if training else "qwen").name
    if out.exists() or out.with_suffix(".npz").exists():
        raise FileExistsError(out)
    if not training:
        d.read(9225)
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
            "sources": [d.PINS[k] for k in ((9207,) if training else (9223, 9225))],
            "revision": q.REVISION,
            "device": "cpu",
            "threads": 4,
            "torch": str(torch.__version__),
            "layout": "Question x gates report value h. Swap reverses the channels, add reproduces prior injection. Unchanged x residual for gate and swap. Errors original and two explicit vs hook. Check compares complete entry with token replay and tests other positions. Times include all diagnostics.",
        },
        results,
    )


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
