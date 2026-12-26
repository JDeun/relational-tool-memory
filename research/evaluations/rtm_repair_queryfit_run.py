"""R7286–87. Carry signed context values along query-weighted directions."""

import sys
from pathlib import Path

import numpy as np
import rtm_repair_querybank_run as prior
import rtm_repair_queryfit_data as src
import torch
from rtm_repair_latepair_run import without_cosine

base = prior.base
SCENES = (5,) + (5, 6, 7, 8) * 5 + (11, 5)
LAYOUT = (
    "0 off, 1:5 relation, 5:9 late fusion, 9:13 query-weighted values, "
    "13:17 swapped weights, 17:21 uniform, 21:23 local reversal and restoration of weighted values. "
    "MidDelta and midDot measure relative length and signed answer projection. "
    "Evidence uses weights times signed projections without contextual vectors."
)


def contextual(bank, order):
    raw = bank[:, 1].double() - bank[:, 2].double()
    length = raw.norm(dim=-1, keepdim=True)
    if raw.ndim != 2 or len(raw) != 64 or not (length > 0).all():
        raise ValueError("Empty role")
    roles = (raw / length).reshape(16, 2, 2, -1).mean(1)
    if order.shape != (128, 4) or not np.array_equal(
        np.sort(order, axis=1), order[:, :1] // 4 * 4 + np.arange(4)
    ):
        raise ValueError("Unmatched records")
    slot = torch.as_tensor(np.repeat(order[:, 0] // 4, 2), device=bank.device)
    return roles[slot]


def carry(h, part, values, axis, stage):
    if (
        stage not in range(23)
        or part.shape != (len(h), 2)
        or values.shape != (len(h), 2, h.size(1))
    ):
        raise ValueError("Invalid context")
    if not (part.abs() <= 1).all() or not (values.norm(dim=-1) <= 1 + 1e-12).all():
        raise ValueError("Invalid projections")
    weights = (3 * part.abs()).softmax(-1)
    if stage < 9:
        weights = torch.zeros_like(weights)
    elif 13 <= stage < 17:
        weights = weights.flip(-1)
    elif 17 <= stage < 21:
        weights = torch.full_like(weights, 0.5)
    coeff = weights * part
    context = (values * coeff.unsqueeze(-1)).sum(1)
    norm = h.double().norm(dim=-1, keepdim=True)
    if not (norm > 0).all():
        raise ValueError("Empty answer")
    after = (h.double() + 0.08 * norm * context).float()
    delta = (after.double() - h.double()) / norm
    return after, {
        "midDelta": delta.norm(dim=-1),
        "midDot": (delta * axis).sum(-1),
        "evidence": coeff.sum(-1),
    }


def step(net, blocks, x, pos, memory, signs, variant, signed, values, stage, ids):
    row = torch.arange(len(x), device=x.device)[:, None]
    trace = {}

    def read(module, args):
        h = args[0]
        if trace or h.dtype != torch.float32 or h.shape[:2] != x.shape:
            raise ValueError("Invalid middle read")
        z = h[row, pos]
        part, agreement, _ = memory.retrieve(z, signs, variant, signed)
        a = agreement if stage >= 5 else torch.zeros_like(signed)
        signal = signed + a * (1 - signed.abs()) if stage else torch.zeros_like(signed)
        trace.update(hidden=z, part=part, case=a, signal=signal)
        value, metrics = carry(h[:, -1], part, values, memory.axis, stage)
        trace.update(metrics)
        if stage >= 9:
            h = h.clone()
            h[:, -1] = value
            return (h, *args[1:])

    def write(module, args):
        if "signal" not in trace or "dot" in trace:
            raise ValueError("Wrong invocation order")
        h = args[0]
        value, delta, dot = memory.write(h[:, -1], trace["signal"], 0.02)
        trace.update(delta=delta, dot=dot)
        if stage:
            h = h.clone()
            h[:, -1] = value
            return (h, *args[1:])

    with (
        blocks[0].register_forward_pre_hook(read),
        blocks[1].register_forward_pre_hook(write),
    ):
        out = net(input_ids=x, use_cache=False, logits_to_keep=1).logits[:, -1]
    if "dot" not in trace:
        raise ValueError("Missing answer hook")
    trace["logits"] = out[:, ids].float()
    return trace


@torch.no_grad()
def capture(net, tok, ids, data, device):
    tags = base.markers(tok, ids)
    records, prompts, pos = base.encode(tok, data, tags)
    model = net.model.language_model
    blocks = model.layers[base.write_block(model)], model.layers[-2]
    pooled = [None] * len(records)
    for idx, x in base.batches(records):
        saved, _ = base.forward(
            net,
            blocks[0],
            x.to(device),
            torch.full((len(idx), 1), x.shape[1] - 1, device=device),
        )
        for k, item in zip(idx, saved["hidden"][:, 0].cpu(), strict=True):
            pooled[k] = item
    bank = torch.stack(pooled).reshape(64, 3, -1)
    head = net.lm_head.weight[ids].detach().float()
    gain = model.norm(torch.ones_like(head[:1]))[0].float()
    axis = base.direction(head, gain)
    memory = prior.QueryMemory(data["gram"], axis).to(device)
    relation = without_cosine(data["gram"], axis, data["beta"]).to(device)
    cross = torch.as_tensor(data["cross"], device=device)
    route = torch.as_tensor(data["route"], device=device)
    positions = torch.as_tensor(pos, device=device)
    variant = torch.as_tensor(
        np.repeat(data["variant"][data["order"]], 2, 0), device=device
    )
    values = contextual(bank.to(device), data["order"])
    batches = list(base.batches(prompts))
    hidden = torch.empty((256, 5, axis.numel()), device=device, dtype=torch.float32)
    panels = []
    for stage, ref in enumerate(SCENES):
        labels, receipt = base.assignments(ref, data)
        relation.replace(torch.as_tensor(receipt, device=device))
        _, d = relation.read(cross, route)
        signed = (d[:, None] * d.new_tensor([1, -1])).flatten()
        signs = torch.as_tensor(labels, device=device)
        metrics = {}
        for idx, x in batches:
            trace = step(
                net,
                blocks,
                x.to(device),
                positions[idx],
                memory,
                signs[idx],
                variant[idx],
                signed[idx],
                values[idx],
                stage,
                ids,
            )
            z = trace.pop("hidden")
            if stage == 0:
                hidden[idx] = z
            trace["repeat"] = (z - hidden[idx]).abs().flatten(1).amax(1)
            for key, t in trace.items():
                if key not in metrics:
                    metrics[key] = t.new_empty((256, t.numel() // len(idx)))
                metrics[key][idx] = t.reshape(len(idx), -1)
        item = {k: t.reshape(128, 2, -1).cpu().numpy() for k, t in metrics.items()}
        item.update(
            labels=labels.reshape(128, 2, 4), drop=d.cpu().numpy(), receipt=receipt
        )
        panels.append(item)
        print("prompt", stage, flush=True)
    return {
        "axis": axis.cpu().numpy(),
        "bank": bank.numpy(),
        "hidden": hidden.reshape(128, 2, 5, -1).cpu().numpy(),
        "historyTokens": np.array(list(map(len, records))).reshape(64, 3),
        "tokens": np.array(list(map(len, prompts))).reshape(128, 2),
        "positions": pos.reshape(128, 2, 5),
        **{k: np.stack([item[k] for item in panels]) for k in panels[0]},
    }


def collect(name, path, root, out, device="cuda"):
    base.run(
        name,
        path,
        root,
        out,
        device,
        source=src,
        base=7285,
        capture_fn=capture,
        layout=LAYOUT,
    )


if __name__ == "__main__":
    collect(sys.argv[1], *(Path(s) for s in sys.argv[2:5]), *sys.argv[5:])
