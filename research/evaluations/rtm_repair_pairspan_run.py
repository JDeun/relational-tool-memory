"""R7313–14. Read paired token spans and apply the result at the answer."""

import sys
from functools import partial
from pathlib import Path

import numpy as np
import rtm_repair_pairspan_data as src
import rtm_repair_querybank_run as prior
import torch
from rtm_repair_grounded_live import ordinary
from rtm_repair_latepair_run import without_cosine
from rtm_repair_pairspan_spans import spans

base = prior.base
SCENES = (5,) + (5, 6, 7, 8) * 5 + (11, 5)
LAYOUT = (
    "0 off; 1:5 relation; 5:9 late fusion; 9:13 paired input/output; "
    "13:17 swapped inputs; 17:21 output only; 21:23 local flip and restore. "
    "Per-variant span projections and signals follow display order. "
    "Additional 3x24 plain, gated and forced stale forwards are recorded separately in liveTokens."
)


def represent(pooled, variant, stage):
    """Share the two contexts of each input without using a receipt polarity."""
    if (
        pooled.ndim != 4
        or pooled.shape[1:3] != (5, 2)
        or variant.shape != (len(pooled), 4)
    ):
        raise ValueError("Invalid span geometry")
    h = pooled.double()
    lengths = h.norm(dim=-1, keepdim=True)
    if not (lengths > 1e-12).all():
        raise ValueError("Invalid span")
    u, v = (h / lengths).unbind(2)
    if 17 <= stage < 21:
        return v
    match = variant[:, None, :] == variant[:, :, None]
    if 13 <= stage < 17:
        match = ~match
    context = torch.bmm(match.double() * 0.5, u[:, :4])
    interaction = torch.cat((context, u[:, 4:]), dim=1) * v
    if not (interaction.norm(dim=-1) > 1e-12).all():
        raise ValueError("Degenerate span product")
    # The shared projection function normalizes each resulting vector.
    return interaction


def step(net, blocks, x, pos, memory, signs, variant, signed, mask, stage, ids):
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
        pooled = (
            torch.bmm(mask.reshape(len(x), 10, x.shape[1]), h.double())
            .reshape(len(x), 5, 2, -1)
            .float()
        )
        learned = memory.retrieve(
            represent(pooled, variant, stage), signs, variant, signed
        )[0]
        extra = (
            learned.mean(1) * (1 - signal.abs())
            if stage >= 9
            else torch.zeros_like(signal)
        )
        trace.update(
            hidden=z,
            pooled=pooled,
            part=part,
            case=a,
            learned=learned,
            extra=extra,
            signal=signal + extra,
        )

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
def capture(net, tok, ids, data, device, *, general=None):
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
    masks = torch.as_tensor(spans(tok, data, prompts, pos), device=device)
    vectors = torch.empty((256, 5, 2, axis.numel()), device=device, dtype=torch.float32)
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
                masks[idx, :, :, : x.shape[1]],
                stage,
                ids,
            )
            z = trace.pop("hidden")
            v = trace.pop("pooled")
            if stage == 0:
                hidden[idx] = z
                vectors[idx] = v
            trace["poolRepeat"] = (v - vectors[idx]).abs().flatten(1).amax(1)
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
    live = (
        {}
        if general is None
        else ordinary(
            net,
            tok,
            device,
            general,
            blocks,
            memory,
            np.zeros(24),
            panels[9]["signal"][:24, 0, 0],
        )
    )
    return {
        **live,
        "pooled": vectors.reshape(128, 2, 5, 2, -1).cpu().numpy(),
        "weights": masks.cpu().numpy(),
        "axis": axis.cpu().numpy(),
        "bank": bank.numpy(),
        "hidden": hidden.reshape(128, 2, 5, -1).cpu().numpy(),
        "historyTokens": np.array(list(map(len, records))).reshape(64, 3),
        "tokens": np.array(list(map(len, prompts))).reshape(128, 2),
        "positions": pos.reshape(128, 2, 5),
        **{k: np.stack([item[k] for item in panels]) for k in panels[0]},
    }


def collect(name, path, root, out, device="cuda"):
    frozen = src.io.load(root / src.DEST.name, src.PINS[7312])
    run = partial(capture, general=frozen["general"])
    base.run(
        name,
        path,
        root,
        out,
        device,
        source=src,
        base=7312,
        capture_fn=run,
        layout=LAYOUT,
    )


if __name__ == "__main__":
    collect(sys.argv[1], *(Path(s) for s in sys.argv[2:5]), *sys.argv[5:])
