"""R7238–39. Select the paired write during the forward pass for each request."""

import sys
from pathlib import Path

import numpy as np
import rtm_repair_querybank_run as prior
import torch
from rtm_repair_freshtrust_layer import LearnedMemory
from rtm_repair_livevalue_layer import route

base = prior.base
LAYOUT = (
    "Six supplied signed histories. Mode per request is 0 off, 1 relation, "
    "2 relation plus attenuated agreement. Drop is canonical. Agreement, "
    "late write and the two answer logits are in each displayed order."
)


def _validate(data, signs, confidence, benefit):
    if (
        signs.shape != (6, 64)
        or signs.dtype.kind != "i"
        or not np.isin(signs, (-1, 1)).all()
        or not np.array_equal(
            signs.reshape(6, 16, 4)[:, :, :2], -signs.reshape(6, 16, 4)[:, :, 2:]
        )
        or confidence.shape != (6, 16)
        or confidence.dtype.kind not in "fiu"
        or not np.isfinite(confidence).all()
        or ((confidence < 0) | (confidence > 1)).any()
        or benefit.shape != (12, 2)
        or benefit.dtype.kind not in "fiu"
        or not np.isfinite(benefit).all()
    ):
        raise ValueError(
            "Invalid signed receipts, pair confidence or benefit coefficients"
        )
    paths = np.asarray(data["route"])
    order = np.asarray(data["order"])
    if (
        paths.shape != (128, 2)
        or paths.dtype.kind not in "iu"
        or not np.isin(paths[:, 0], range(8)).all()
        or not np.isin(paths[:, 1], (0, 1)).all()
        or order.shape != (128, 4)
        or order.dtype.kind not in "iu"
        or not np.array_equal(
            np.sort(order, axis=1), 4 * (paths @ [2, 1])[:, None] + np.arange(4)
        )
        or not np.array_equal(data["variant"], np.arange(64) % 2)
    ):
        raise ValueError("Invalid history routing")


def _rule(modes, tickets, confidence, benefit):
    def select(stage, u, agree, e, d):
        mode, late = route(d, agree, confidence, benefit)
        modes[tickets] = mode
        return torch.zeros_like(u), late

    return select


@torch.no_grad()
def capture(net, tok, ids, data, device, signs, confidence, benefit):
    """Record six batched interventions with one shared decision per prompt pair."""
    signs, confidence, benefit = map(np.asarray, (signs, confidence, benefit))
    _validate(data, signs, confidence, benefit)
    records, prompts, pos = base.encode(tok, data, base.markers(tok, ids))
    tokens = np.array(list(map(len, prompts))).reshape(128, 2)
    if (tokens[:, 0] != tokens[:, 1]).any():
        raise ValueError("Each request requires equal-length display orders")
    batches = []
    for idx, batch in base.batches(prompts):
        if (
            len(idx) % 2
            or (idx[::2] % 2).any()
            or not np.array_equal(idx[::2] + 1, idx[1::2])
        ):
            raise ValueError("Display pair split or permuted across batches")
        batches.append((torch.as_tensor(idx, device=device), batch))

    model = net.model.language_model
    layer, answer = model.layers[base.write_block(model)], model.layers[-2]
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
    bank = base.TagBank(torch.stack(pooled).reshape(64, 3, -1)).to(device)
    head = net.lm_head.weight[ids].detach().float()
    gain = model.norm(torch.ones_like(head[:1]))[0].float()
    axis = base.direction(head, gain)
    memory = prior.QueryMemory(data["gram"], axis).to(device)
    beta = torch.as_tensor(data["beta"]).clone()
    beta[-4:] = 0
    learned = LearnedMemory(data["gram"], axis, beta).to(device)
    cross = torch.as_tensor(data["cross"], device=device)
    paths = torch.as_tensor(data["route"], dtype=torch.long, device=device)
    slots = 2 * paths[:, 0] + paths[:, 1]
    order = torch.as_tensor(
        data["order"], dtype=torch.long, device=device
    ).repeat_interleave(2, dim=0)
    variant = torch.as_tensor(data["variant"], device=device)[order]
    positions = torch.as_tensor(pos, device=device)
    confidence = torch.as_tensor(confidence, dtype=torch.float64, device=device)
    benefit = torch.as_tensor(benefit, dtype=torch.float64, device=device)
    polarity = torch.tensor([1, -1], device=device).repeat(128)
    modes = torch.full((6, 128), -1, dtype=torch.int8, device=device)
    logits = torch.empty((6, 256, 2), dtype=torch.float32, device=device)
    late = torch.empty((6, 256), dtype=torch.float64, device=device)
    agree = torch.empty_like(late)
    drop = torch.empty((6, 128), dtype=torch.float64, device=device)
    for stage, receipt in enumerate(torch.as_tensor(signs, device=device)):
        memory.replace(receipt)
        learned.replace(receipt)
        _, u = memory.read(cross, paths)
        _, d = learned.read(cross, paths)
        drop[stage] = d
        labels = receipt[order] * polarity[:, None]
        oriented = u.repeat_interleave(2) * polarity
        signed = d.repeat_interleave(2) * polarity
        for idx, x in batches:
            tickets = idx[::2] // 2
            rule = _rule(
                modes[stage], tickets, confidence[stage, slots[tickets]], benefit
            )
            trace, last = prior.intervene(
                net,
                layer,
                answer,
                x.to(device),
                positions[idx],
                order[idx],
                labels[idx],
                variant[idx],
                bank,
                memory,
                oriented[idx],
                stage=2,
                extended=(rule, signed[idx]),
            )
            logits[stage, idx] = last[:, ids].float()
            agree[stage, idx] = trace["agree"]
            late[stage, idx] = trace["late"]
        print("prompt", stage, flush=True)
    if (modes < 0).any():
        raise ValueError("Missing live decision")
    return {
        "logits": logits.reshape(6, 128, 2, 2).cpu().numpy(),
        "mode": modes.cpu().numpy(),
        "late": late.reshape(6, 128, 2).cpu().numpy(),
        "agree": agree.reshape(6, 128, 2).cpu().numpy(),
        "drop": drop.cpu().numpy(),
        "tokens": tokens,
        "historyTokens": np.array(list(map(len, records))).reshape(64, 3),
    }


def collect(name, path, root, out, device="cuda"):
    import rtm_repair_livevalue_data as src

    j = src.MODELS.index(name)
    panel = src.io.load(root / src.DEST.name, src.PINS[7237])
    signs, confidence, benefit = (
        panel["signs"],
        panel["confidence"],
        panel["benefit"][j].copy(),
    )

    def live(net, tok, ids, data, device):
        return capture(net, tok, ids, data, device, signs, confidence, benefit)

    base.run(
        name,
        path,
        root,
        out,
        device,
        source=src,
        base=7237,
        capture_fn=live,
        layout=LAYOUT,
    )


if __name__ == "__main__":
    collect(sys.argv[1], *(Path(s) for s in sys.argv[2:5]), *sys.argv[5:])
