"""R7067/68. Contrast input and result states inside two frozen decoders."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_failure_log_read as checkpoint
import rtm_repair_iodelta_data as src
import torch
from rtm_repair_aliasbind_run import paired_batches
from rtm_repair_iodelta_layer import DeltaMemory
from rtm_repair_relay_spans import _offsets

MODES = range(8)


def body_mask(tok, prompts, batch):
    rows = []
    for text, ids in zip(prompts, batch, strict=True):
        a, b, line, _, _ = text.split("\n")
        heading, sep, body = line.partition(": ")
        if not sep or heading not in ("Request", "요청"):
            raise ValueError("Invalid request layout")
        start = len(a) + len(b) + len(heading) + 4
        marks = [start + i for i, ch in enumerate(body) if ch == "`"]
        if len(marks) != 4:
            raise ValueError("Expected exactly two visible literals")
        ranges = [
            (marks[0] + 1, marks[1]),
            (marks[2] + 1, marks[3]),
            (start, start + len(body)),
        ]
        offsets = _offsets(tok, str(text), ids)
        masks = torch.tensor(
            [
                [lo < right and hi > left and hi > lo for lo, hi in offsets]
                for left, right in ranges
            ]
        )
        if not masks.any(1).all() or masks[:, -1].any() or (masks[0] & masks[1]).any():
            raise ValueError("Incomplete or overlapping literal tokens")
        rows.append(masks)
    return torch.stack(rows)


@torch.no_grad()
def measure(net, ids, tokens, mask, scope, mem, mode):
    layer = net.model.language_model.layers[-2]
    records = []

    def hook(module, args):
        x = args[0]
        if x.shape[:2] != tokens.shape or x.dtype != torch.float32:
            raise ValueError("Expected full fp32 residuals")
        weights = mask.float() / mask.sum(-1, keepdim=True)
        pooled = weights @ x
        parts = pooled.reshape(-1, 2, 3, x.size(-1)).mean(1)
        state = x[:, -1].reshape(-1, 2, x.size(-1))
        saved = {"parts": parts, "state": state}
        records.append(saved)
        if mem is None:
            return None
        edited, score = mem(parts, state, scope, mode)
        saved["score"] = score
        saved["projection"] = (
            (edited - state).double() * mem.axis[scope[:, 0], None, :]
        ).sum(-1) / state.double().norm(dim=-1)
        if hasattr(mem, "head_axis"):
            saved["headProjection"] = ((edited - state).double() * mem.head_axis).sum(
                -1
            ) / state.double().norm(dim=-1)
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


def labels(receipt, history, stage):
    if stage in (2, 7):
        return -receipt
    if stage == 4:
        return np.where(history[:, 0] == 4, -receipt, receipt)
    return receipt.copy()


def capture(net, tok, ids, data, device):
    hist = collect(net, tok, ids, device, data["history"])
    result = {"history" + k[0].upper() + k[1:]: v for k, v in hist.items()}
    memory = DeltaMemory(
        hist["parts"], hist["state"], data["historyIndex"], data["receipt"]
    ).to(device)
    result["axis"] = memory.axis.cpu().numpy().copy()
    for field, idx, n in [
        ("calibration", "calibrationIndex", 2),
        ("prompt", "index", 8),
    ]:
        rows = []
        for stage in range(n):
            memory.replace(labels(data["receipt"], data["historyIndex"], stage))
            row = collect(net, tok, ids, device, data[field], data[idx], memory, stage)
            for key in ("parts", "state", "tokens"):
                if stage and not np.array_equal(rows[0][key], row[key]):
                    raise ValueError("Changed pre-write states")
            rows.append(row)
            print(field, stage, flush=True)
        for key in rows[0]:
            dest = key if field == "prompt" else field + key[0].upper() + key[1:]
            result[dest] = (
                rows[0][key]
                if key in ("parts", "state", "tokens")
                else np.stack([r[key] for r in rows])
            )
    return result


def run(name, path, root, out, device="cuda"):
    from rtm_repair_slotread_run import ordinary
    from rtm_trust_local_qwen import ORDINARY

    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    start = perf_counter()
    j = src.MODELS.index(name)
    n = 7067 + j
    dest = out / src.file(n, name).name
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    data = src.io.load(root / src.DEST.name, src.PINS[7066])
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
    allowed = {
        k: data[k]
        for k in ("history", "historyIndex", "receipt", "prompt", "calibration")
    }
    allowed["index"] = data["index"][:, :2]
    allowed["calibrationIndex"] = data["calibrationIndex"][:, :2]
    raw = capture(net, tok, ids, allowed, device)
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
            "sources": [src.PINS[x] for x in (7066, 6899 + j)],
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
                "paired": 1024,
                "calibration": 256,
                "history": 128,
                "ordinary": 2 * len(ORDINARY),
            },
            "forwardTokens": {
                "calibration": 2 * int(raw["calibrationTokens"].sum()),
                "paired": 8 * int(raw["tokens"].sum()),
                "history": int(raw["historyTokens"].sum()),
                "ordinary": 2 * sum(len(tok(p).input_ids) for p in ORDINARY),
            },
            "layout": "Parts by ticket, input/output/body, width. Scores by stage, ticket, difference/output/body key. Test stages are blank, relation, inverted, restored, group 4 inverted, restored, body, body inverted. Calibration uses only first two stages. The hook sees only group, language and visible text.",
        },
        raw,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(x) for x in sys.argv[2:5]), *sys.argv[5:])
