"""R7169–70. Retrieve hidden examples at the query during the same forward pass."""

import sys
from pathlib import Path

import numpy as np
import rtm_repair_querybank_data as src
import rtm_repair_reliant_run as base
import torch
from rtm_repair_querybank_layer import QueryMemory, strengths

SCENES = (5,) * 7 + (5, 6, 7, 8) * 2 + (6, 7, 8, 11, 5)
LAYOUT = (
    "Stages 0 to 6 blank, native, early only, previous contextual and u, negative early, unattenuated early, fused late. "
    "7:11 query plus late, 11:15 late u, 15:18 fused late with damaged labels. "
    "18 local reversal, 19 restoration. Signs align with displayed options. "
    "part has one projection per past input. delta and dot measure the last-token change in the middle block. "
    "caseDelta and caseDot measure old writes at the example markers. Strength is u in canonical order."
)


def intervene(
    net,
    layer,
    answer,
    x,
    pos,
    episodes,
    labels,
    variant,
    bank,
    memory,
    u,
    stage,
    extended=None,
):
    trace = {}
    rows = torch.arange(len(x), device=x.device)[:, None]

    def mid(module, args):
        if trace:
            raise ValueError("Repeated retrieval")
        h = args[0]
        if h.shape[:2] != x.shape or h.dtype != torch.float32:
            raise ValueError("Expected full FP32 sequence")
        keys = h[rows, pos]
        part, agree, e = memory.retrieve(keys, labels, variant, u)
        if extended is None:
            early, late = strengths(stage, u, agree, e)
        else:
            rule, d = extended
            early, late = rule(stage, u, agree, e, d)
        previous, caseDelta, caseDot = bank(
            keys[:, :4], episodes, labels, "contextual" if stage == 3 else "off"
        )
        edit, delta, dot = memory.write(h[:, -1], early, 0.04)
        trace.update(
            hidden=keys,
            part=part,
            agree=agree,
            episode=e,
            early=early,
            late=late,
            caseDelta=caseDelta,
            caseDot=caseDot,
            delta=delta,
            dot=dot,
        )
        z = h.clone()
        if stage == 3:
            z[rows, pos[:, :4]] = previous
        z[:, -1] = edit
        return (z, *args[1:])

    def end(module, args):
        if "late" not in trace or "lateDot" in trace:
            raise ValueError("Invalid layer order")
        z = args[0].clone()
        edit, delta, dot = memory.write(z[:, -1], trace["late"], 0.02)
        trace.update(lateDelta=delta, lateDot=dot)
        z[:, -1] = edit
        return (z, *args[1:])

    with layer.register_forward_pre_hook(mid), answer.register_forward_pre_hook(end):
        logits = net(input_ids=x, use_cache=False, logits_to_keep=1).logits[:, -1]
    if "lateDot" not in trace:
        raise ValueError("Missing late write")
    return trace, logits


@torch.no_grad()
def capture(net, tok, ids, data, device, extension=None):
    tags = base.markers(tok, ids)
    records, prompts, pos = base.encode(tok, data, tags)
    model = net.model.language_model
    layer = model.layers[base.write_block(model)]
    answer = model.layers[-2]
    pooled = [None] * len(records)
    for idx, x in base.batches(records):
        saved, _ = base.forward(
            net,
            layer,
            x.to(device),
            torch.full((len(idx), 1), x.size(1) - 1, device=device),
        )
        for n, v in zip(idx, saved["hidden"][:, 0].cpu(), strict=True):
            pooled[n] = v
    stored = torch.stack(pooled).reshape(64, 3, -1)
    bank = base.TagBank(stored).to(device)
    head = net.lm_head.weight[ids].detach().float()
    gain = model.norm(torch.ones_like(head[:1]))[0].float()
    axis = base.direction(head, gain)
    memory = QueryMemory(data["gram"], axis).to(device)
    cross = torch.as_tensor(data["cross"], device=device)
    route = torch.as_tensor(data["route"], device=device)
    order = np.repeat(data["order"], 2, 0)
    variant = data["variant"][order]
    hidden = np.empty((256, 5, stored.size(-1)), np.float32)
    result = {
        "bank": stored.numpy(),
        "historyTokens": np.array(list(map(len, records))).reshape(64, 3),
        "tagIds": tags,
        "positions": pos.reshape(128, 2, 5),
        "tokens": np.array(list(map(len, prompts))).reshape(128, 2),
        "head": head.cpu().numpy(),
        "gain": gain.cpu().numpy(),
        "axis": axis.cpu().numpy(),
    }
    batches = list(base.batches(prompts))
    panels = []
    scenes = SCENES
    if extension is not None:
        extra, factory, rule = extension
        scenes = scenes + extra
        alternative = factory(data["gram"], axis, data["beta"]).to(device)
    for stage, reference in enumerate(scenes):
        y, receipt = base.assignments(reference, data)
        memory.replace(torch.as_tensor(receipt, device=device))
        read, u = memory.read(cross, route)
        oriented = (u[:, None] * u.new_tensor([1, -1])).flatten()
        if extension is not None:
            alternative.replace(torch.as_tensor(receipt, device=device))
            _, d = alternative.read(cross, route)
            signed = (d[:, None] * d.new_tensor([1, -1])).flatten()
        metrics = {
            "labels": y,
            "marker": np.empty((256, 4), np.int64),
            "logits": np.empty((256, 2), np.float32),
        }
        for idx, batch in batches:
            x = batch.clone()
            loc = torch.as_tensor(pos[idx])
            rows = torch.arange(len(idx))[:, None]
            if stage == 1:
                x[rows, loc[:, :4]] = torch.as_tensor(
                    tags[np.where(y[idx] < 0, 2, y[idx])]
                )
            metrics["marker"][idx] = x[rows, loc[:, :4]].numpy()
            trace, last = intervene(
                net,
                layer,
                answer,
                x.to(device),
                loc.to(device),
                torch.as_tensor(order[idx], device=device),
                torch.as_tensor(y[idx], device=device),
                torch.as_tensor(variant[idx], device=device),
                bank,
                memory,
                oriented[idx],
                stage,
                (rule, signed[idx]) if extension is not None else None,
            )
            before = trace.pop("hidden").cpu().numpy()
            if stage == 0:
                hidden[idx] = before
            if stage >= 2 and not np.array_equal(hidden[idx], before):
                raise ValueError("Unexpected change before the intervention")
            for key, tensor in trace.items():
                if key not in metrics:
                    metrics[key] = np.empty((256, tensor.numel() // len(idx)))
                metrics[key][idx] = tensor.reshape(len(idx), -1).cpu().numpy()
            metrics["logits"][idx] = last[:, ids].float().cpu().numpy()
        values = {k: x.reshape(128, 2, -1) for k, x in metrics.items()}
        values.update(
            read=read.cpu().numpy(),
            strength=u.cpu().numpy(),
            weight=memory.weight.cpu().numpy().copy(),
        )
        if extension is not None:
            values["drop"] = d.cpu().numpy()
        panels.append(values)
        print("prompt", stage, flush=True)
    result["hidden"] = hidden.reshape(128, 2, 5, -1)
    result.update({k: np.stack([row[k] for row in panels]) for k in panels[0]})
    return result


def collect(name, path, root, out, device="cuda"):
    base.run(
        name,
        path,
        root,
        out,
        device,
        source=src,
        base=7168,
        capture_fn=capture,
        layout=LAYOUT,
    )


if __name__ == "__main__":
    collect(sys.argv[1], *(Path(s) for s in sys.argv[2:5]), *sys.argv[5:])
