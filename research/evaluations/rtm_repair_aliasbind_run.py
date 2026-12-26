"""R7037/38. Exchange the paired answer residual before the final two blocks."""

import json
import sys
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_failure_log_read as checkpoint
import rtm_repair_aliasbind_data as src
import torch
from torch import nn


class AliasMemory(nn.Module):
    """Retain two signed receipts, optional active inspection and resolved binding."""

    def __init__(self):
        super().__init__()
        self.register_buffer("receipts", torch.empty((0, 3), dtype=torch.int8))
        self.register_buffer("binding", torch.empty(0, dtype=torch.int8))

    def replace(self, records):
        values = torch.as_tensor(records, device=self.receipts.device)
        if values.ndim != 2 or values.shape[1] != 3 or not len(values):
            raise ValueError("Expected two receipts and an optional check")
        old, other, probe = values.unbind(1)
        if not (((old == 1) | (old == -1)) & ((other == 1) | (other == -1))).all():
            raise ValueError("Invalid old receipt")
        agree = old == other
        if not torch.where(agree, probe == 0, (probe == 1) | (probe == -1)).all():
            raise ValueError("Unresolved conflict or unnecessary inspection")
        self.receipts = values.to(torch.int8).clone()
        self.binding = torch.where(agree, old, probe).to(torch.int8).clone()

    def forward(self, x, idx):
        if (
            x.ndim != 3
            or len(x) != 2 * len(idx)
            or len(set(idx)) != len(idx)
            or not idx
            or min(idx) < 0
            or max(idx) >= len(self.binding)
        ):
            raise ValueError("Expected two adjacent display orders per item")
        previous = x[:, -1].reshape(len(idx), 2, -1)
        reverse = (self.binding[idx] < 0)[:, None, None]
        current = torch.where(reverse, previous.flip(1), previous)
        out = x.clone()
        out[:, -1] = current.reshape(len(x), -1)
        delta = (current.float() - previous.float()).norm(
            dim=-1
        ) / previous.float().norm(dim=-1)
        return out, delta


def records(data, mapping):
    """Enumerate both possible routes, alternating agreement and active resolution."""
    group, _, _, variant = data["index"].T
    old = data["signal"][group, mapping, 1]
    fresh = data["signal"][group, mapping, 2]
    return np.column_stack(
        [old, np.where(variant, -old, old), np.where(variant, fresh, 0)]
    )


def paired_batches(tok, prompts):
    by_length = defaultdict(list)
    for i, order in enumerate(prompts):
        tokens = [tok(str(p), return_tensors="pt").input_ids[0] for p in order]
        if (
            len(tokens) != 2
            or tokens[0].shape != tokens[1].shape
            or tokens[0][-1] != tokens[1][-1]
        ):
            raise ValueError("Need aligned answer positions across the two orders")
        by_length[len(tokens[0])].append((i, torch.stack(tokens)))
    for length in sorted(by_length):
        group = by_length[length]
        for start in range(0, len(group), 4):
            ids, pairs = zip(*group[start : start + 4], strict=True)
            yield list(ids), torch.cat(pairs)


@torch.no_grad()
def intervene(net, tokens, ids, ledger, idx):
    layers = net.model.language_model.layers
    changes = []

    def hook(layer, args):
        if args[0].shape[:2] != tokens.shape:
            raise ValueError("Incomplete residual")
        out, delta = ledger(args[0], idx)
        changes.append(delta)
        return (out, *args[1:])

    with layers[-2].register_forward_pre_hook(hook):
        keep = torch.tensor([tokens.shape[1] - 1], device=tokens.device)
        output = net(input_ids=tokens, use_cache=False, logits_to_keep=keep)
    if len(changes) != 1:
        raise ValueError("Unexpected memory hook count")
    return output.logits[:, -1, ids].float().reshape(len(idx), 2, 2), changes[0]


def capture(net, tok, ids, data, device):
    mem = AliasMemory().to(device)
    logits = np.empty((3, 64, 2, 2), dtype=np.float32)
    delta = np.empty((3, 64, 2), dtype=np.float32)
    lengths = np.zeros_like(delta, dtype=np.int64)
    history = []
    orientation = []
    for step, mapping in enumerate((0, 1, 0)):
        mem.replace(records(data, mapping))
        history.append(mem.receipts.cpu().numpy().copy())
        orientation.append(mem.binding.cpu().numpy().copy())
        for idx, batch in paired_batches(tok, data["prompt"]):
            if lengths[step, idx].any():
                raise ValueError("Repeated item")
            result, change = intervene(net, batch.to(device), ids, mem, idx)
            lengths[step, idx] = batch.size(1)
            logits[step, idx] = result.cpu().numpy()
            delta[step, idx] = change.cpu().numpy()
        print("captured", step, flush=True)
    if (
        not lengths.all()
        or (lengths != lengths[0]).any()
        or delta[::2].any()
        or (delta[1] <= 0).any()
    ):
        raise ValueError("Invalid intervention")
    return {
        "tokens": lengths[0],
        "logits": logits,
        "delta": delta,
        "receipts": np.stack(history),
        "binding": np.stack(orientation),
    }


def run(name, path, root, out, device="cuda"):
    from rtm_repair_slotread_run import ordinary
    from rtm_trust_local_qwen import ORDINARY

    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    start = perf_counter()
    j = src.MODELS.index(name)
    n = 7037 + j
    dest = out / src.file(n, name).name
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    data = src.io.load(root / src.DEST.name, src.PINS[7036])
    prior = root / f"rtm-autoresearch-{6899 + j}-prefix-repair-dispatch-{name}.json"
    src.io.load(prior, src.PINS[6899 + j])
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
    original = ordinary(net, tok, device)
    raw = capture(net, tok, ids, data, device)
    after = ordinary(net, tok, device)
    raw.update(
        ordinaryError=(original - after).abs().amax(-1).numpy(),
        ordinaryFirst=original.argmax(-1).numpy(),
        ordinaryLast=after.argmax(-1).numpy(),
    )
    if versions != [p._version for p in net.parameters()] or not all(
        np.isfinite(x).all() for x in raw.values()
    ):
        raise ValueError("Changed backbone or nonfinite output")
    src.io.save(
        dest,
        {
            "run": n,
            "registration": src.REG,
            "sources": [src.PINS[x] for x in (7036, 6899 + j)],
            "name": name,
            "device": device,
            "hardware": torch.cuda.get_device_name() if device == "cuda" else "CPU",
            "revision": rev,
            "ids": ids,
            "prefix": prefix,
            "mapped": mapped,
            "torch": str(torch.__version__),
            "block": len(net.model.language_model.layers) - 2,
            "seconds": perf_counter() - start,
            "forwardRows": {"paired": 384, "ordinary": 2 * len(ORDINARY)},
            "forwardTokens": {
                "paired": 3 * int(raw["tokens"].sum()),
                "ordinary": 2 * sum(len(tok(p).input_ids) for p in ORDINARY),
            },
            "layout": "Stage normal, swapped, restored by ticket, display order and A/B logit. Tokens by ticket/order. Delta is relative last-token change. Receipts retain two reports plus a fresh active probe only if disagreeing. Binding is +1 normal, -1 swapped.",
        },
        raw,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(x) for x in sys.argv[2:5]), *sys.argv[5:])
