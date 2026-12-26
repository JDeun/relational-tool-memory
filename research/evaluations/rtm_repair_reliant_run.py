"""R7109/R7110. Factorial writes to four historical positions and the last token."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_failure_log_read as checkpoint
import rtm_repair_reliant_data as src
import torch
from rtm_repair_axisprobe_run import direction
from rtm_repair_reliant_layer import KernelMemory
from rtm_repair_tagbank_layer import TagBank, labels
from rtm_repair_tagbank_run import batches, encode, forward, markers, write_block
from rtm_repair_unique_run import general

STAGES = (0, 1, 8, 8, 8, 8, 9, 10, 11, 12, 13, 14, 15)


def assignments(stage, data):
    if not 0 <= stage < 16:
        raise ValueError("Invalid intervention")
    code = (STAGES + (12, 13, 15))[stage]
    y = labels(code, data["route"], data["order"], data["receipt"], data["variant"])
    # Obtain the same signed labels in canonical order without using the live outcome.
    route = np.array(list(np.ndindex(8, 2)))
    order = np.arange(64).reshape(16, 4)
    receipt = labels(code, route, order, data["receipt"], data["variant"])[:, 0].ravel()
    if not np.array_equal(y[:, 0], receipt[data["order"]]):
        raise ValueError("Inconsistent visible assignments")
    if stage in (13, 14):
        return -y.reshape(-1, 4), -receipt
    return y.reshape(-1, 4), receipt


def coupled(block, late, strength, *args):
    written = []

    def inject(module, inputs):
        state = inputs[0]
        answer, delta, dot = late(state[:, -1], strength)
        written.append((delta, dot))
        result = state.clone()
        result[:, -1] = answer
        return (result, *inputs[1:])

    with block.register_forward_pre_hook(inject):
        saved, last = forward(*args)
    if len(written) != 1:
        raise ValueError("Missing or repeated answer write")
    saved["lateDelta"], saved["lateDot"] = written[0]
    return saved, last


@torch.no_grad()
def capture(net, tok, ids, data, device, *, extended=False, followon=False):
    trained = "beta" in data
    if trained and not extended:
        raise ValueError("Learned readout requires the extended controls")
    count = 19 if trained else (16 if extended else len(STAGES))
    if followon:
        from rtm_repair_followon_layer import REFERENCE, ResidualBank

        if not trained:
            raise ValueError("Follow-up requires trained readout")
        count += len(REFERENCE)
    tags = markers(tok, ids)
    records, prompts, pos = encode(tok, data, tags)
    block = net.model.language_model.layers
    layer = block[write_block(net.model.language_model)]
    pooled = [None] * len(records)
    for idx, x in batches(records):
        saved, _ = forward(
            net,
            layer,
            x.to(device),
            torch.full((len(idx), 1), x.size(1) - 1, device=device),
        )
        for n, v in zip(idx, saved["hidden"][:, 0].cpu(), strict=True):
            pooled[n] = v
    bank = torch.stack(pooled).reshape(64, 3, -1)
    memory = (ResidualBank if followon else TagBank)(bank).to(device)
    order = np.repeat(data["order"], 2, axis=0)
    result = {
        "historyTokens": np.array(list(map(len, records))).reshape(64, 3),
        "bank": bank.numpy(),
        "tagIds": tags,
        "positions": pos.reshape(128, 2, 5),
        "tokens": np.array(list(map(len, prompts))).reshape(128, 2),
    }
    batches_cpu = list(batches(prompts))
    hidden = np.empty((256, 5, bank.size(-1)), dtype=np.float32)
    head = net.lm_head.weight[ids].detach().float()
    gain = net.model.language_model.norm(torch.ones_like(head[:1]))[0].float()
    axis = direction(head, gain)
    late = KernelMemory(data["gram"], axis).to(device)
    if trained:
        from rtm_repair_freshtrust_layer import LearnedMemory

        late = LearnedMemory(data["gram"], axis, data["beta"]).to(device)
    route = torch.as_tensor(data["route"], device=device)
    cross = torch.as_tensor(data["cross"], device=device)
    result.update(
        head=head.cpu().numpy(),
        gain=gain.cpu().numpy(),
        axis=axis.cpu().numpy(),
        read=np.zeros((count, 128, 4)),
        weight=np.zeros((count, 16, 4)),
        strength=np.zeros((count, 128)),
    )
    stages = []
    for stage in range(count):
        reference = REFERENCE[stage - 19] if stage >= 19 else stage
        y, receipt = assignments(reference if reference < 16 else 5, data)
        mode = "off" if stage in (0, 1, 3, 17) else "contextual"
        if stage >= 3:
            late.replace(torch.as_tensor(receipt, device=device))
            if stage in (16, 17):
                read, u = KernelMemory.read(late, cross, route)
            else:
                read, u = late.read(cross, route, stage == 4)
            result["read"][stage] = read.cpu().numpy()
            result["weight"][stage] = late.weight.cpu().numpy()
            result["strength"][stage] = u.cpu().numpy()
        strength = (result["strength"][stage, :, None] * np.array([1, -1])).ravel()
        metrics = {
            "lateDelta": np.empty((256, 1)),
            "lateDot": np.empty((256, 1)),
            "labels": y,
            "marker": np.empty((256, 4), dtype=np.int64),
            "logits": np.empty((256, 2), dtype=np.float32),
            "delta": np.empty((256, 4)),
            "dot": np.empty((256, 4)),
        }
        for idx, batch in batches_cpu:
            x = batch.clone()
            loc = torch.as_tensor(pos[idx])
            r = torch.arange(len(idx))[:, None]
            if stage == 1:
                x[r, loc[:, :4]] = torch.as_tensor(
                    tags[np.where(y[idx] < 0, 2, y[idx])]
                )
            metrics["marker"][idx] = x[r, loc[:, :4]].numpy()
            values = torch.as_tensor(strength[idx], device=device)
            if stage >= 19:
                mode = "off" if 27 <= stage <= 33 else (stage, values)
            saved, last = coupled(
                block[-2],
                late,
                torch.zeros_like(values) if stage == 36 else values,
                net,
                layer,
                x.to(device),
                loc.to(device),
                memory,
                torch.as_tensor(order[idx], device=device),
                torch.as_tensor(y[idx], device=device),
                mode,
            )
            for key in ("dot", "delta", "lateDelta", "lateDot"):
                metrics[key][idx] = saved[key].cpu().numpy()
            metrics["logits"][idx] = last[:, ids].float().cpu().numpy()
            if stage == 0:
                hidden[idx] = saved["hidden"].cpu().numpy()
            if stage >= 2 and not np.array_equal(
                hidden[idx], saved["hidden"].cpu().numpy()
            ):
                raise ValueError("Neutral residual changed before the write")
        stages.append(metrics)
        print("prompt", stage, flush=True)
    result["hidden"] = hidden.reshape(128, 2, 5, -1)
    for key in stages[0]:
        result[key] = np.stack([z[key] for z in stages]).reshape(count, 128, 2, -1)
    return result


def run(
    name,
    path,
    root,
    out,
    device="cuda",
    *,
    source=src,
    base=7108,
    capture_fn=None,
    layout=None,
    extended=False,
    followon=False,
):

    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    start = perf_counter()
    j = source.MODELS.index(name)
    n = base + 1 + j
    dest = out / source.file(n, name).name
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    data = source.io.load(root / source.DEST.name, source.PINS[base])
    prior = root / f"rtm-autoresearch-{6899 + j}-prefix-repair-dispatch-{name}.json"
    source.io.load(prior, source.PINS[6899 + j])
    meta = json.loads(prior.read_text())
    net, tok, rev, mapped = checkpoint.reader(name, path, out)
    ids, prefix = checkpoint.alternatives(tok)
    if (
        net.training
        or any(p.requires_grad for p in net.parameters())
        or rev != meta["revision"]
        or ids != meta["ids"]
    ):
        raise ValueError("Changed backbone")
    net.to(device)
    versions = [p._version for p in net.parameters()]
    original = general(net, tok, device, data["general"])
    allowed = {
        k: data[k]
        for k in (
            "gram",
            "cross",
            "history",
            "order",
            "receipt",
            "description",
            "intro",
            "context",
            "request",
            "query",
            "tail",
        )
    }
    if "beta" in data:
        allowed["beta"] = data["beta"]
    allowed["route"] = data["index"][:, :2].copy()
    allowed["variant"] = data["historyIndex"][:, 3].copy()
    if capture_fn is None:
        raw = capture(
            net, tok, ids, allowed, device, extended=extended, followon=followon
        )
    else:
        if not layout or extended or followon:
            raise ValueError("Custom capture requires an explicit stage layout")
        raw = capture_fn(net, tok, ids, allowed, device)
    after = general(net, tok, device, data["general"])
    raw.update(
        ordinaryError=(original - after).abs().amax(-1).numpy(),
        ordinaryFirst=original.argmax(-1).numpy(),
        ordinaryLast=after.argmax(-1).numpy(),
    )
    if versions != [p._version for p in net.parameters()] or not all(
        np.isfinite(x).all() for x in raw.values()
    ):
        raise ValueError("Changed backbone or nonfinite output")
    source.io.save(
        dest,
        {
            "run": n,
            "registration": source.REG,
            "sources": [source.PINS[x] for x in (base, 6899 + j)],
            "name": name,
            "device": device,
            "hardware": torch.cuda.get_device_name() if device == "cuda" else "CPU",
            "revision": rev,
            "ids": ids,
            "prefix": prefix,
            "mapped": mapped,
            "torch": str(torch.__version__),
            "answerBlock": len(net.model.language_model.layers) - 2,
            "block": write_block(net.model.language_model),
            "seconds": perf_counter() - start,
            "forwardRows": {
                "paired": len(raw["logits"]) * 256,
                "history": 192,
                "ordinary": 2 * len(data["general"]),
            },
            "forwardTokens": {
                "paired": len(raw["logits"]) * int(raw["tokens"].sum()),
                "history": int(raw["historyTokens"].sum()),
                "ordinary": 2
                * sum(len(tok(str(p)).input_ids) for p in data["general"]),
            },
            "layout": layout
            or "Stages blank, native, early, late, both unweighted, both in six receipt states, group two reversed, repaired. Read and strength by stage and ticket before option permutation. Weight by stage, slot and channel. Early metrics per episode and late relative norm and projection along the unit answer axis per display order."
            + (
                " Extra stages 13 and 14 reverse the retained receipt of 9 and 10 respectively, then 15 restores clean."
                if extended
                else ""
            )
            + (
                " Stages 16/17 use the original hybrid score jointly and late only. Stage 18 restores the learned readout. All other weighted writes use frozen beta."
                if "beta" in data
                else ""
            )
            + (
                " Stages 19 to 26 add residual writes by state. Stages 27 to 33 are the remaining late-only states. Stages 34 to 39 are local reversal, restore, early only (strength retained for gating), no centering, no gating and restore."
                if followon
                else ""
            ),
        },
        raw,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(x) for x in sys.argv[2:5]), *sys.argv[5:])
