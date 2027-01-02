"""R7340–41. Read candidate-rule evidence from the two current receipt signs."""

import sys
from functools import partial
from pathlib import Path

import numpy as np
import rtm_repair_querybank_run as prior
import rtm_repair_ruleprobe_data as src
import torch
from rtm_repair_grounded_live import ordinary
from rtm_repair_latepair_run import without_cosine

base = prior.base
SCENES = (5,) + (5, 6, 7, 8) * 7 + (11, 5)
LAYOUT = (
    "0 off, 1:5 structural, 5:9 fusion, 9:13 no probe, 13:17 random, 17:21 active, "
    "21:25 active swap, 25:29 random swap, 29:31 local flip then restore on active. "
    "Three additional sets of 24 ordinary requests use a plain, explicitly gated or forced stale write."
)


class Hypotheses(torch.nn.Module):
    """Two historical names determine the weight on each program-pair bucket."""

    def __init__(self, mass, reindex, route):
        super().__init__()
        if mass.shape != (7, 128, 4, 2) or reindex.shape != (16, 2) or np.any(mass < 0):
            raise ValueError("Incomplete rule evidence")
        self.register_buffer("mass", torch.as_tensor(mass, dtype=torch.double))
        self.register_buffer(
            "positions", torch.as_tensor(reindex[route @ np.array([2, 1])])
        )

    def forward(self, receipt, stage):
        if stage not in range(31):
            raise ValueError("Unknown phase")
        if stage < 9:
            return self.mass.new_zeros(256)
        method = (0, 2, 3, 6, 5, 3)[(stage - 9) // 4]
        m = self.mass[method]
        pos = (receipt[self.positions] > 0).long()
        weights = (pos[:, 0] * 2 + pos[:, 1])[:, None] == torch.arange(
            4, device=m.device
        )
        a, b = (m * (1 + 6 * weights[:, :, None])).sum(1).unbind(-1)
        z = (a - b) / (a + b).clamp(min=1)
        return torch.stack((z, -z), dim=1).flatten()


def step(net, blocks, x, pos, memory, signs, variant, signed, rule, stage, ids):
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
        signal = rule + signal * (1 - rule.abs())
        trace.update(hidden=z, part=part, case=a, rule=rule, signal=signal)

    def write(module, args):
        if "signal" not in trace or "dot" in trace:
            raise ValueError("Wrong invocation order")
        h = args[0]
        state = h[:, -1]
        trace.update(answer=state)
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
def capture(net, tok, ids, data, device, *, mass, reindex, general=None):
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
    vectors = torch.empty((256, axis.numel()), device=device, dtype=torch.float32)
    batches = list(base.batches(prompts))
    for idx, _ in batches:
        if (
            len(idx) % 2
            or np.any(idx[::2] % 2)
            or not np.array_equal(idx[::2] + 1, idx[1::2])
        ):
            raise ValueError("Displays must be adjacent for the same query")
    hidden = torch.empty((256, 5, axis.numel()), device=device, dtype=torch.float32)
    solver = Hypotheses(mass, reindex, data["route"]).to(device)
    panels = []
    for stage, ref in enumerate(SCENES):
        labels, receipt = base.assignments(ref, data)
        observed = torch.as_tensor(receipt, device=device)
        relation.replace(observed)
        rule = solver(observed, stage)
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
                rule[idx],
                stage,
                ids,
            )
            z = trace.pop("hidden")
            v = trace.pop("answer")
            if stage == 0:
                hidden[idx] = z
                vectors[idx] = v
            trace["answerRepeat"] = (v - vectors[idx]).abs().flatten(1).amax(1)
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
            panels[17]["signal"][:24, 0, 0],
        )
    )
    return {
        **live,
        "answer": vectors.reshape(128, 2, -1).cpu().numpy(),
        "axis": axis.cpu().numpy(),
        "bank": bank.numpy(),
        "hidden": hidden.reshape(128, 2, 5, -1).cpu().numpy(),
        "historyTokens": np.array(list(map(len, records))).reshape(64, 3),
        "tokens": np.array(list(map(len, prompts))).reshape(128, 2),
        "positions": pos.reshape(128, 2, 5),
        **{k: np.stack([item[k] for item in panels]) for k in panels[0]},
    }


def collect(name, path, root, out, device="cuda"):
    frozen = src.io.load(root / src.DEST.name, src.PINS[7339])
    run = partial(
        capture,
        general=frozen["general"],
        mass=frozen["mass"],
        reindex=frozen["reindex"],
    )
    base.run(
        name,
        path,
        root,
        out,
        device,
        source=src,
        base=7339,
        capture_fn=run,
        layout=LAYOUT,
    )


if __name__ == "__main__":
    collect(sys.argv[1], *(Path(s) for s in sys.argv[2:5]), *sys.argv[5:])
