"""R9181. Edit the last residual just before Qwen's post-attention RMSNorm."""

import sys
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter

import numpy as np
import qwen35_checkpoint as q
import rtm_repair_memodayresidualsign_data as data
import torch
from rtm_repair_memodaypacked_layer import GENERAL
from rtm_repair_memodayquerysign_train import QueryMemory, observe
from rtm_repair_memodayreflect_train import batch, forward
from rtm_repair_memodayresidualsign_train import check_block


class ResidualMemory(QueryMemory):
    def __init__(self, origin):
        super().__init__()
        self.register_buffer("origin", torch.from_numpy(origin))

    def write(self, v, slots=None, tenant=None, zero=False):
        if slots is None and tenant is None:
            return v
        if (
            not self.ready
            or slots is None
            or tenant not in (0, 1)
            or slots.shape != (len(v),)
            or not torch.all((slots >= 0) & (slots < 64))
        ):
            raise ValueError("Missing or invalid experience")
        s = self.relation[tenant, slots, None]
        other = -v if zero else 2 * self.origin[slots % 2] - v
        return torch.where(s > 0, v, other)


@contextmanager
def edit(block, row, col, mem, slots=None, tenant=None, zero=False):
    calls = []

    def change(module, args):
        # In this pinned Qwen block, the same freshly formed sum is held by
        # the skip path. Replacing only the argument would leave the skip intact.
        v = args[0]
        if slots is not None:
            v[row, col] = mem.write(v[row, col], slots, tenant, zero)
        elif mem.write(v) is not v:
            raise ValueError("Unbound path changed")
        calls.append(1)

    with block.post_attention_layernorm.register_forward_pre_hook(change):
        yield
    if calls != [1]:
        raise ValueError("Expected one post-attention normalization")


def general(net, tok, block, mem):
    def predict(ids):
        return net(input_ids=ids, use_cache=False, logits_to_keep=1).logits[0, -1]

    rows = []
    for text, _, _ in GENERAL:
        ids = torch.tensor([tok(text, add_special_tokens=True).input_ids])
        before = predict(ids)
        with edit(block, None, None, mem):
            after = predict(ids)
        rows.append(
            torch.stack([(before - after).abs().max(), before.argmax(), after.argmax()])
        )
    return torch.stack(rows).numpy()


def external(block, heads):
    prepared = {}
    down = block.mlp.down_proj.weight.double()
    for key in ("center", "zero"):
        loc, sd, w, b = [
            torch.from_numpy(heads[key + "_" + k]) for k in ("loc", "sd", "w", "bias")
        ]
        w = w / sd
        prepared[key] = w, b - (loc * w).sum(-1), w @ down
    return prepared


def projections(block, prepared, lang, v, reflection):
    m = block.mlp

    def factors(x):
        n = block.post_attention_layernorm(x)
        return m.gate_proj(n), m.up_proj(n)

    t, u = factors(v)
    total = (prepared["zero"][2][lang] * t.double() * u.double()).sum(-1)
    w, b, r = prepared["center"]

    def folded(state, gate, up):
        z = m.act_fn(gate) * up
        return (
            (state.double() * w[lang]).sum(-1)
            + b[lang]
            + (z.double() * r[lang]).sum(-1)
        )

    return torch.stack(
        [folded(v, t, u), folded(reflection, *factors(reflection))]
    ), total


@torch.no_grad()
def capture(net, tok, bank, origin, heads):
    block = net.model.language_model.layers[16]
    check_block(block)
    mem = ResidualMemory(origin)
    prepared = external(block, heads)
    signs = []
    for right in bank["right"]:
        mem.update(torch.from_numpy(bank["left"]), torch.from_numpy(right))
        signs.append(mem.relation.numpy().copy())
    result = {"origin": origin, "direction": np.stack(signs)}
    for k in ("x", "a", "y", "minus", "center", "zero"):
        result[k] = np.empty((64, 4, 1024), np.float32)
    errors = np.empty((32, 5))
    check = np.empty(3)
    fold = np.empty((2, 64, 4))
    total = np.empty((64, 4))
    seconds = np.empty(32)

    def terminal(t):
        return t + block.mlp(block.post_attention_layernorm(t))

    for i in range(32):
        start = perf_counter()
        ids, slots = batch(tok, bank["questions"], bank["reports"], i)
        states = []

        def keep(module, args, output, states=states):
            states.append(output.clone())

        with (
            block.linear_attn.register_forward_hook(keep),
            block.register_forward_hook(keep),
        ):
            h, kwargs, y, row, col = forward(net, ids)
        a, baseline = states
        x = h[row, col]
        v = x + a[row, col]
        center = 2 * mem.origin[slots % 2] - v
        negative = int(mem.relation[0, slots[0]] > 0)
        if not (
            torch.all(mem.relation[negative, slots] == -1)
            and torch.all(mem.relation[1 - negative, slots] == 1)
        ):
            raise ValueError("Mismatched batch sign")
        changed = []
        for tenant, zero in (
            (1 - negative, False),
            (negative, False),
            (negative, True),
        ):
            with edit(block, row, col, mem, slots, tenant, zero):
                changed.append(block(h, **kwargs))
        positive, centered, opposite = changed

        def reverse(q, slots=slots, tenant=negative):
            return mem(q, slots, tenant)

        with observe(block, col, reverse):
            query = block(h, **kwargs)[row, col]
        other = (torch.stack(changed) - baseline).abs()
        other[:, row, col] = 0
        errors[i] = torch.stack(
            [
                (positive - baseline).abs().max(),
                (terminal(v) - y).abs().max(),
                (terminal(center) - centered[row, col]).abs().max(),
                (terminal(-v) - opposite[row, col]).abs().max(),
                other.max(),
            ]
        ).numpy()
        if i == 0:
            for which, (tenant, zero) in enumerate(
                ((1 - negative, False), (negative, False), (negative, True))
            ):
                with edit(block, row, col, mem, slots, tenant, zero):
                    _, _, full, _, _ = forward(net, ids)
                check[which] = (full - changed[which][row, col]).abs().max().item()
        sl = slice(2 * i, 2 * i + 2)
        for k, state in (
            ("x", x),
            ("a", a[row, col]),
            ("y", y),
            ("minus", query),
            ("center", centered[row, col]),
            ("zero", opposite[row, col]),
        ):
            result[k][sl] = state.reshape(2, 4, -1).numpy()
        val, tsum = projections(block, prepared, slots % 2, v, center)
        fold[:, sl] = val.reshape(2, 2, 4).numpy()
        total[sl] = tsum.reshape(2, 4).numpy()
        seconds[i] = perf_counter() - start
        if i % 4 == 3:
            print(
                "Policies",
                i + 1,
                round(seconds[: i + 1].sum(), 1),
                "max difference",
                errors[: i + 1].max(),
                flush=True,
            )
    result.update(
        {
            "fold": fold,
            "sum": total,
            "errors": errors,
            "check": check,
            "seconds": seconds,
            "general": general(net, tok, block, mem),
        }
    )
    return result


def main(path, dest):
    out = dest / data.file(9181, "qwen").name
    if out.exists() or out.with_suffix(".npz").exists():
        raise FileExistsError(out)
    torch.set_num_threads(4)
    net, tok = q.load_checkpoint(path)
    versions = [p._version for p in net.parameters()]
    result = capture(
        net, tok, data.read(9178), data.read(9179)["origin"], data.read(9180)
    )
    if versions != [p._version for p in net.parameters()] or not all(
        np.isfinite(x).all() for x in result.values()
    ):
        raise ValueError("Parameters changed or non-finite capture")
    data.io.save(
        out,
        {
            "run": 9181,
            "registration": data.REG,
            "sources": [data.PINS[k] for k in (9178, 9179, 9180)],
            "torch": str(torch.__version__),
            "revision": q.REVISION,
            "device": "cpu",
            "threads": 4,
            "layout": "Last-token residual before post-attention norm in block 17. Clean query reversal, centroid and origin reflection. Sign-by-phase via actual memory updates. External folded centered scores (+ then -), zero-head projected gate/up product without bias. Errors: positive identity, terminal reference, center and zero terminal checks, untouched tokens. First batch via full entry point for three signs. General next-token vocabulary and elapsed batch seconds including diagnostics.",
        },
        result,
    )


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
