"""R7253–54. Edit the current query and re-read it after downstream processing."""

import sys
from pathlib import Path

import numpy as np
import rtm_repair_querybank_run as prior
import rtm_repair_queryshift_data as src
import torch
from rtm_repair_latepair_run import without_cosine
from rtm_repair_queryshift_layer import shift

base = prior.base
REFERENCES = (5, *(5, 6, 7, 8) * 3, 11, 5)
POLARITY = (0,) * 5 + (1,) * 4 + (-1,) * 4 + (1, 1)
# A joint reversal negates both the residual coefficient and the signed
# contrast. Record the four distinct changed markers and verify all repeats.
SAVED = (5, 7, 9, 11)
LAYOUT = (
    "Stage 0 neutral, then four receipt states for late-only reads, positive shifts and negative shifts. "
    "13 reverses group 2 only and 14 restores it. Edited and tailQuery store stages 5,7,9,11. "
    "Repeat errors compare all stages with the corresponding stored markers. "
    "Tail is the unmodified five-marker read at the penultimate block."
)


def intervene(net, blocks, x, pos, labels, variant, d, axis, memory, stage):
    trace = {}
    rows = torch.arange(len(x), device=x.device)

    def mid(module, args):
        h = args[0]
        if trace or h.dtype != torch.float32 or h.shape[:2] != x.shape:
            raise ValueError("Invalid middle input")
        keys = h[rows[:, None], pos]
        edit, part = shift(keys, labels, variant, d, axis, POLARITY[stage])
        trace.update(hidden=keys, edited=edit, part=part)
        if POLARITY[stage]:
            result = h.clone()
            result[rows, pos[:, 4]] = edit
            return (result, *args[1:])

    def late(module, args):
        if "part" not in trace or "tail" in trace:
            raise ValueError("Invalid hook order")
        h = args[0]
        if h.shape[:2] != x.shape or h.dtype != torch.float32:
            raise ValueError("Late block discarded query markers")
        keys = h[rows[:, None], pos]
        parts, agree, e = memory.retrieve(keys, labels, variant, d)
        signal = d + e if stage else torch.zeros_like(d)
        answer, delta, dot = memory.write(h[:, -1], signal, 0.02)
        trace.update(
            tail=keys, latePart=parts, agree=agree, signal=signal, delta=delta, dot=dot
        )
        if stage:
            result = h.clone()
            result[:, -1] = answer
            return (result, *args[1:])

    with (
        blocks[0].register_forward_pre_hook(mid),
        blocks[1].register_forward_pre_hook(late),
    ):
        # An integer lets Gemma 4 truncate the residual stream before shared
        # KV layers. Request one explicit position to preserve the full stream.
        model = net.model.language_model
        shared = getattr(model, "first_kv_shared_layer_idx", len(model.layers))
        keep = (
            torch.tensor([x.size(1) - 1], device=x.device)
            if shared < len(model.layers)
            else 1
        )
        out = net(input_ids=x, use_cache=False, logits_to_keep=keep).logits[:, -1]
    if "signal" not in trace:
        raise ValueError("Missing answer read")
    return trace, out


@torch.no_grad()
def capture(net, tok, ids, data, device):
    tags = base.markers(tok, ids)
    records, prompts, pos = base.encode(tok, data, tags)
    model = net.model.language_model
    blocks = model.layers[base.write_block(model)], model.layers[-2]
    if (
        blocks[0] is blocks[1]
        or (pos[:, 4] >= np.array(list(map(len, prompts))) - 1).any()
    ):
        raise ValueError(
            "Require separate middle and late reads and a query before the answer"
        )
    pooled = [None] * len(records)
    for idx, x in base.batches(records):
        saved, _ = base.forward(
            net,
            blocks[0],
            x.to(device),
            torch.full((len(idx), 1), x.shape[1] - 1, device=device),
        )
        for n, v in zip(idx, saved["hidden"][:, 0].cpu(), strict=True):
            pooled[n] = v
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
    batches = list(base.batches(prompts))
    hidden = torch.empty((256, 5, axis.numel()), device=device, dtype=torch.float32)
    tail = torch.empty_like(hidden)
    edited = hidden.new_empty((4, 256, axis.numel()))
    downstream = torch.empty_like(edited)
    output = {
        "bank": bank.numpy(),
        "axis": axis.cpu().numpy(),
        "positions": pos.reshape(128, 2, 5),
        "historyTokens": np.array(list(map(len, records))).reshape(64, 3),
        "tokens": np.array(list(map(len, prompts))).reshape(128, 2),
    }
    panels = []
    for stage, ref in enumerate(REFERENCES):
        y, receipt = base.assignments(ref, data)
        relation.replace(torch.as_tensor(receipt, device=device))
        _, score = relation.read(cross, route)
        signed = (score[:, None] * score.new_tensor([1, -1])).flatten()
        signs = torch.as_tensor(y, device=device)
        metrics = {}
        for idx, x in batches:
            loc = positions[idx]
            trace, out = intervene(
                net,
                blocks,
                x.to(device),
                loc,
                signs[idx],
                variant[idx],
                signed[idx],
                axis,
                memory,
                stage,
            )
            h = trace.pop("hidden")
            r = trace.pop("tail")
            q = trace.pop("edited")
            if stage == 0:
                hidden[idx] = h
                tail[idx] = r
            if stage in SAVED:
                k = SAVED.index(stage)
                edited[k, idx] = q
                downstream[k, idx] = r[:, 4]
            if stage < 5:
                a, b = hidden[idx, 4], tail[idx, 4]
            else:
                k = (0, 0, 1, 1, 2, 2, 3, 3, 0, 0)[stage - 5]
                a, b = edited[k, idx], downstream[k, idx]
            trace["repeat"] = torch.stack(
                [
                    (h - hidden[idx]).abs().flatten(1).amax(1),
                    (r[:, :4] - tail[idx, :4]).abs().flatten(1).amax(1),
                    (q - a).abs().amax(1),
                    (r[:, 4] - b).abs().amax(1),
                ],
                1,
            )
            trace["logits"] = out[:, ids].float()
            for key, tensor in trace.items():
                if key not in metrics:
                    metrics[key] = tensor.new_empty((256, tensor.numel() // len(idx)))
                metrics[key][idx] = tensor.reshape(len(idx), -1)
        row = {k: x.reshape(128, 2, -1).cpu().numpy() for k, x in metrics.items()}
        row.update(drop=score.cpu().numpy(), labels=y.reshape(128, 2, 4))
        panels.append(row)
        print("prompt", stage, flush=True)
    output.update(
        hidden=hidden.reshape(128, 2, 5, -1).cpu().numpy(),
        tail=tail.reshape(128, 2, 5, -1).cpu().numpy(),
        edited=edited.reshape(4, 128, 2, -1).cpu().numpy(),
        tailQuery=downstream.reshape(4, 128, 2, -1).cpu().numpy(),
    )
    output.update({k: np.stack([row[k] for row in panels]) for k in panels[0]})
    return output


def collect(name, path, root, out, device="cuda"):
    base.run(
        name,
        path,
        root,
        out,
        device,
        source=src,
        base=7252,
        capture_fn=capture,
        layout=LAYOUT,
    )


if __name__ == "__main__":
    collect(sys.argv[1], *(Path(x) for x in sys.argv[2:5]), *sys.argv[5:])
