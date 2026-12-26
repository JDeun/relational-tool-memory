"""R7052/53. Read query content and write a role direction learned from past answers."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_failure_log_read as checkpoint
import rtm_repair_casewrite_data as src
import torch
from rtm_repair_aliasbind_run import paired_batches
from rtm_repair_casewrite_layer import CaseMemory
from rtm_repair_relay_spans import _offsets

MODES = ("blank", "exchange", "write", "write", "write")


def body_mask(tok, prompts, batch):
    rows = []
    for text, ids in zip(prompts, batch, strict=True):
        a, b, line, _, _ = text.split("\n")
        header, sep, body = line.partition(": ")
        if header not in ("Request", "요청") or not sep or not body:
            raise ValueError("Invalid request")
        start = len(a) + len(b) + 2 + len(header) + len(sep)
        end = start + len(body)
        spans = _offsets(tok, str(text), ids)
        active = [lo < end and hi > start and hi > lo for lo, hi in spans]
        if not any(active) or active[-1]:
            raise ValueError("Missing or leaking request tokens")
        rows.append(active)
    return torch.tensor(rows, dtype=torch.bool)


@torch.no_grad()
def measure(net, ids, tokens, mask, scope, mem, mode):
    layer = net.model.language_model.layers[-2]
    records = []

    def hook(module, args):
        x = args[0]
        if x.shape[:2] != tokens.shape or x.dtype != torch.float32:
            raise ValueError("Expected full fp32 residuals")
        count = mask.sum(1, keepdim=True)
        key = ((x * mask[..., None]).sum(1) / count).reshape(-1, 2, x.size(-1)).mean(1)
        state = x[:, -1].reshape(-1, 2, x.size(-1))
        saved = {"key": key, "state": state}
        records.append(saved)
        if mem is None:
            return None
        edited, score = mem(key, state, scope[:, 0], scope[:, 1], mode)
        saved["score"] = score
        saved["delta"] = (edited - state).double().norm(dim=-1) / state.double().norm(
            dim=-1
        )
        updated = x.clone()
        updated[:, -1] = edited.reshape(len(x), -1)
        return (updated, *args[1:])

    with layer.register_forward_pre_hook(hook):
        kept = torch.tensor([tokens.size(1) - 1], device=tokens.device)
        output = net(input_ids=tokens, use_cache=False, logits_to_keep=kept)
    if len(records) != 1:
        raise ValueError("Repeated or missing case read")
    row = records[0]
    row["logits"] = output.logits[:, -1, ids].float().reshape(-1, 2, 2)
    return {name: array.cpu().numpy() for name, array in row.items()}


def collect(net, tok, ids, device, prompts, scope=None, mem=None, mode=None):
    if prompts.shape != (64, 2) or (
        mem is not None and (scope.shape != (64, 2) or mode not in MODES)
    ):
        raise ValueError("Expected paired orders and only visible routing data")
    arrays = {}
    lengths = np.zeros_like(prompts, dtype=np.int64)
    for idx, batch in paired_batches(tok, prompts):
        if lengths[idx].any():
            raise ValueError("Repeated prompt")
        mask = body_mask(tok, prompts[idx].ravel(), batch)
        route = None if scope is None else torch.as_tensor(scope[idx], device=device)
        fields = measure(net, ids, batch.to(device), mask.to(device), route, mem, mode)
        for name, val in fields.items():
            if name not in arrays:
                arrays[name] = np.empty((len(prompts), *val.shape[1:]), dtype=val.dtype)
            arrays[name][idx] = val
        lengths[idx] = batch.size(1)
    if not lengths.all():
        raise ValueError("Incomplete pairs")
    return {**arrays, "tokens": lengths}


def capture(net, tok, ids, data, device):
    train = collect(net, tok, ids, device, data["history"])
    result = {"history" + k[0].upper() + k[1:]: v for k, v in train.items()}
    mem = CaseMemory(
        train["key"], train["state"], data["historyIndex"], data["receipt"]
    ).to(device)
    result["axis"] = mem.axis.cpu().numpy().copy()
    rows = []
    for i, mode in enumerate(MODES):
        # Only the association of the four local records is challenged. The
        # earlier learned direction from other groups remains frozen.
        mem.replace(data["receipt"] * (-1 if i == 3 else 1))
        row = collect(
            net, tok, ids, device, data["prompt"], data["index"][:, :2], mem, mode
        )
        for key in ("state", "key", "tokens"):
            if i == 0:
                result[key] = row[key]
            elif not np.array_equal(result[key], row[key]):
                raise ValueError("Pre-write input changed")
        rows.append(row)
        print("captured", i, flush=True)
    for k in ("logits", "score", "delta"):
        result[k] = np.stack([x[k] for x in rows])
    return result


def run(name, path, root, out, device="cuda"):
    from rtm_repair_slotread_run import ordinary
    from rtm_trust_local_qwen import ORDINARY

    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    start = perf_counter()
    j = src.MODELS.index(name)
    n = 7052 + j
    dest = out / src.file(n, name).name
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    data = src.io.load(root / src.DEST.name, src.PINS[7051])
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
            "sources": [src.PINS[x] for x in (7051, 6899 + j)],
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
            "forwardRows": {
                "paired": 640,
                "history": 128,
                "ordinary": 2 * len(ORDINARY),
            },
            "forwardTokens": {
                "paired": 5 * int(raw["tokens"].sum()),
                "history": int(raw["historyTokens"].sum()),
                "ordinary": 2 * sum(len(tok(p).input_ids) for p in ORDINARY),
            },
            "layout": "History key and answer states are from one paired pass. Test scores and logits by disabled, fixed exchange, history write, local inversion, restored. Stage, ticket, display, A/B for logits. Queries only expose group and language. Keys and base states are pre-write.",
        },
        raw,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(x) for x in sys.argv[2:5]), *sys.argv[5:])
