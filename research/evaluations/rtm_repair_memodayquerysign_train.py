"""R9156. Measure block-17 outputs with an actual sign on each last query."""

import sys
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import qwen35_checkpoint as q
import rtm_repair_memodayquerysign_data as data
import torch
from rtm_repair_memodaypacked_layer import GENERAL
from rtm_repair_memodayreflect_train import batch, forward
from rtm_repair_memodaytenantflip_layer import Memory
from torch import nn


class QueryMemory(Memory):
    """Use the unchanged identity-checked two-hop update, then sign read queries."""

    def __init__(self):
        nn.Module.__init__(self)
        self.register_buffer("first", torch.empty(2, 64, 2, dtype=torch.long))
        self.register_buffer("second", torch.empty(2, 64, 2, 2, dtype=torch.long))
        self.register_buffer("relation", torch.zeros(2, 64))
        self.ready = False

    def forward(self, query, slots=None, tenant=None):
        if slots is None and tenant is None:
            return query
        if (
            not self.ready
            or tenant not in (0, 1)
            or slots is None
            or slots.shape != (query.shape[0],)
            or torch.any((slots < 0) | (slots >= 64))
        ):
            raise ValueError("Missing or invalid evidence address")
        return query * self.relation[tenant, slots, None, None]


@contextmanager
def observe(block, col, edit):
    """Capture the actual kernel's recurrent state without changing keys or values."""
    attn = block.linear_attn
    original = attn.chunk_gated_delta_rule
    log = {}
    row = torch.arange(len(col))

    def call(query, key, value, **kw):
        if (
            "state" in log
            or not kw.get("use_qk_l2norm_in_kernel")
            or kw.get("initial_state") is not None
        ):
            raise ValueError("Expected one uncached chunked attention call")
        new = query.clone()
        selected = query[row, col]
        new[row, col] = edit(selected)
        log["query"] = new[row, col].clone()
        kw["output_final_state"] = True
        output, state = original(new, key, value, **kw)
        if state is None:
            raise ValueError("Missing recurrent state")
        log["state"] = state.detach().clone()
        return output, state

    def save(module, args, out):
        log["attention"] = out.clone()

    with (
        patch.object(attn, "chunk_gated_delta_rule", call),
        attn.register_forward_hook(save),
    ):
        yield log
    if set(log) != {"attention", "query", "state"}:
        raise ValueError("Incomplete signed attention capture")


def verify_branches(plus, minus, row, col):
    a = plus["attention"]
    b = minus["attention"]
    token = (a[row, col] + b[row, col]).abs().max()
    other = (a - b).abs()
    other[row, col] = 0
    return torch.stack(
        [
            (plus["query"] + minus["query"]).abs().max(),
            token,
            other.max(),
            (plus["state"] - minus["state"]).abs().max(),
        ]
    ).numpy()


def unbound(net, tok, block, mem):
    result = []
    for question, _, _ in GENERAL:
        text = tok(question, add_special_tokens=True).input_ids
        ids = torch.tensor([text])

        def predict(ids=ids):
            return net(input_ids=ids, use_cache=False, logits_to_keep=1).logits[0, -1]

        baseline = predict()
        with observe(block, torch.tensor([len(text) - 1]), mem):
            other = predict()
        result.append(
            torch.stack(
                [(baseline - other).abs().max(), baseline.argmax(), other.argmax()]
            )
        )
    return torch.stack(result).numpy()


@torch.no_grad()
def capture(net, tok, obs, training):
    block = net.model.language_model.layers[16]
    if (
        block.block_type != "linear_attention"
        or block.linear_attn.out_proj.bias is not None
    ):
        raise ValueError("Expected bias-free linear attention output")
    mem = QueryMemory()
    prefix = "train_" if training else ""
    result = {}
    if not training:
        phases = []
        for right in obs["right"]:
            mem.update(torch.from_numpy(obs["left"]), torch.from_numpy(right))
            phases.append(mem.relation.numpy().copy())
        result["direction"] = np.stack(phases)
    states = {k: torch.empty((64, 4, 1024)) for k in ("x", "a", "y", "minus")}
    errors = np.empty((32, 4))
    check = np.empty(2)
    elapsed = np.empty(32)
    for i in range(32):
        begin = perf_counter()
        lines, slots = batch(tok, obs[prefix + "questions"], obs[prefix + "reports"], i)
        col = torch.tensor([len(s) - 1 for s in lines])
        row = torch.arange(len(col))
        if training:

            def plus(q):
                return q

            def minus(q):
                return -q
        else:
            negative = int(mem.relation[0, slots[0]] > 0)

            def plus(q, slots=slots, t=1 - negative):
                return mem(q, slots, t)

            def minus(q, slots=slots, t=negative):
                return mem(q, slots, t)

        with observe(block, col, plus) as pos:
            h, kwargs, y, _, _ = forward(net, lines)
        with observe(block, col, minus) as neg:
            reflected = block(h, **kwargs)[row, col]
        errors[i] = verify_branches(pos, neg, row, col)
        if i == 0:
            _, _, plain, _, _ = forward(net, lines)
            with observe(block, col, minus):
                _, _, flipped, _, _ = forward(net, lines)
            check[:] = [
                (plain - y).abs().max().item(),
                (flipped - reflected).abs().max().item(),
            ]
        for name, x in (
            ("x", h[row, col]),
            ("a", pos["attention"][row, col]),
            ("y", y),
            ("minus", reflected),
        ):
            states[name][2 * i : 2 * i + 2] = x.reshape(2, 4, -1)
        elapsed[i] = perf_counter() - begin
        if i % 8 == 7:
            print(
                "Training" if training else "Test",
                i + 1,
                round(elapsed[: i + 1].sum(), 1),
                flush=True,
            )
    result.update({k: v.numpy() for k, v in states.items()})
    result.update({"errors": errors, "check": check, "seconds": elapsed})
    if training:
        old = data.earlier.old.read(9118)
        result["prior"] = np.array(
            [
                np.max(np.abs(result[k] - old[prior]))
                for k, prior in (("x", "b16"), ("y", "b17"))
            ]
        )
    else:
        result["general"] = unbound(net, tok, block, mem)
    return result


def main(path, dest, training=True):
    n = 9156 if training else 9158
    out = dest / data.file(n, "train" if training else "qwen").name
    if out.exists() or out.with_suffix(".npz").exists():
        raise FileExistsError(out)
    obs = data.read(9155)
    if not training:
        data.read(9157)
    torch.set_num_threads(4)
    net, tok = q.load_checkpoint(path)
    versions = [p._version for p in net.parameters()]
    result = capture(net, tok, obs, training)
    if versions != [p._version for p in net.parameters()] or not all(
        np.isfinite(x).all() for x in result.values()
    ):
        raise ValueError("Nonfinite output or model changed")
    dependencies = (9118, 9155) if training else (9155, 9157)
    data.io.save(
        out,
        {
            "run": n,
            "registration": data.REG,
            "sources": [data.PINS[k] for k in dependencies],
            "revision": q.REVISION,
            "torch": str(torch.__version__),
            "device": "cpu",
            "layout": "Last real token: x before block 17, attention contribution a, original y, query-negated minus. Per-batch maximum errors of opposite query, opposite attention, other tokens, final recurrence. First-batch full-forward baselines. Seconds include diagnostics. Training compares B captures. Test includes actual updated directions per phase and unbound vocabulary checks.",
        },
        result,
    )


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
