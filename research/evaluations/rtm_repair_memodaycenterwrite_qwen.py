"""R9252. Amplify differences of normalized report values in Qwen's MLP."""

import sys
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter

import numpy as np
import qwen35_checkpoint as q
import rtm_repair_memodaycenterwrite_data as d
import torch
from rtm_repair_memodaygate_layer import GateMemory
from rtm_repair_memodaygate_train import live
from rtm_repair_memodaypacked_layer import GENERAL
from rtm_repair_memodayspan_layer import summarize
from rtm_repair_memodayspan_train import through


@contextmanager
def intervene(block, mem, positions=None, slots=None, tenant=None):
    if positions is None:
        if slots is not None or tenant is not None:
            raise ValueError("Incomplete routing")
        yield
        return
    if slots is None or tenant is None:
        raise ValueError("Incomplete routing")
    values = []

    def before(module, args):
        a, b, _ = summarize(args[0], positions)
        first = mem.pick(a, b, slots, tenant)
        other = mem.pick(b, a, slots, tenant)
        values.append(2 * module.forward(first) - module.forward(other))

    def replace(module, args):
        v = args[0].clone()
        v[torch.arange(len(v)), positions[:, 2]] = values[0]
        return (v,)

    with (
        block.post_attention_layernorm.register_forward_pre_hook(before),
        block.mlp.up_proj.register_forward_pre_hook(replace),
    ):
        yield
    if len(values) != 1:
        raise ValueError("Expected a single block invocation")


def general(model, tok, block, mem):
    def run(ids):
        return model(input_ids=ids, use_cache=False, logits_to_keep=1).logits[0, -1]

    rows = []
    for text, _, _ in GENERAL:
        ids = torch.tensor([tok(text, add_special_tokens=True).input_ids])
        old = run(ids)
        with intervene(block, mem):
            new = run(ids)
        rows.append(torch.stack([(new - old).abs().max(), old.argmax(), new.argmax()]))
    return torch.stack(rows).numpy()


@torch.no_grad()
def capture(model, tok, bank):
    block = model.model.language_model.layers[16]
    norm, mlp = block.post_attention_layernorm, block.mlp
    mem = GateMemory()
    directions = []
    for right in bank["right"]:
        mem.update(torch.from_numpy(bank["left"]), torch.from_numpy(right))
        directions.append(mem.relation.numpy().copy())
    out = {
        k: np.empty((64, 4, 1024), np.float32) for k in ("a", "b", "x", "z17", "center")
    }
    out.update({k: np.empty((2, 64, 4, 1024), np.float32) for k in ("h", "contrast")})
    out.update(
        direction=np.stack(directions), check=np.empty((2, 2)), errors=np.empty((32, 4))
    )
    started = perf_counter()
    for i in range(32):
        tokens, pos, post, parts = live(model, tok, bank, i)
        a, b, x, z = parts
        slots = torch.arange(2 * i, 2 * i + 2).repeat_interleave(4)
        sl = slice(2 * i, 2 * i + 2)
        g = mlp.act_fn(mlp.gate_proj(norm(x)))

        def finish(v, x=x, g=g):
            return x + mlp.down_proj(g * mlp.up_proj(v))

        u, v = norm(a), norm(b)
        center = finish((u + v) / 2)
        for k, item in zip(
            ("a", "b", "x", "z17", "center"), (*parts, center), strict=True
        ):
            out[k][sl] = item.reshape(2, 4, -1).numpy()
        out["errors"][i, 0] = (x + mlp(norm(x)) - z).abs().max().item()
        h = [finish(u), finish(v)]
        out["errors"][i, 3] = (center - (h[0] + h[1]) / 2).abs().max().item()
        for j, sign in enumerate((1, -1)):
            tenant = (mem.relation[0, slots] != sign).long()
            r = mem.pick(a, b, slots, tenant)
            other = mem.pick(b, a, slots, tenant)
            new = finish(2 * norm(r) - norm(other))
            out["errors"][i, 1 + j] = (new - (2 * h[j] - h[1 - j])).abs().max().item()
            out["contrast"][j, sl] = new.reshape(2, 4, -1).numpy()
            out["h"][j, sl] = h[j].reshape(2, 4, -1).numpy()
            if i == 0:
                with intervene(block, mem, pos, slots, tenant):
                    _, _, direct = through(model, tokens)
                row, col = torch.arange(8), pos[:, 2]
                diff = (direct - post).abs()
                diff[row, col] = 0
                out["check"][j] = [
                    (direct[row, col] - new).abs().max().item(),
                    diff.max().item(),
                ]
        if i % 8 == 7:
            print("Panel", i + 1, round(perf_counter() - started, 1), "s", flush=True)
    out["general"] = general(model, tok, block, mem)
    return out


def main(path, dest):
    out = dest / d.file(9252, "qwen").name
    if out.exists() or out.with_suffix(".npz").exists():
        raise FileExistsError(out)
    d.prev.gate.read(9225)
    torch.set_num_threads(4)
    net, tok = q.load_checkpoint(path)
    versions = [p._version for p in net.parameters()]
    raw = capture(net, tok, d.read(9251))
    if versions != [p._version for p in net.parameters()] or not all(
        np.isfinite(v).all() for v in raw.values()
    ):
        raise ValueError("Model mutated or invalid states")
    d.io.save(
        out,
        {
            "run": 9252,
            "registration": d.REG,
            "sources": [d.PINS[k] for k in (9225, 9251)],
            "device": "cpu",
            "threads": 4,
            "revision": q.REVISION,
            "torch": str(torch.__version__),
            "layout": "Contrast changes normalized MLP values only. Errors original, amplified A, amplified B, centered. Check first-batch isolated hook at the selected and all other positions. Unrouted general inputs bypass the write.",
        },
        raw,
    )


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
