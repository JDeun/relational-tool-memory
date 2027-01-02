"""R7058/59. Test new requests with a single localized case inversion and repair."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_failure_log_read as checkpoint
import rtm_repair_casetransfer_data as src
import torch
from rtm_repair_casewrite_run import CaseMemory, collect

MODES = ("blank", "exchange", "write", "write", "write", "write", "write")


def labels(receipt, history, stage):
    if stage not in range(7):
        raise ValueError("Unknown stage")
    if stage == 3:
        return -receipt
    if stage == 5:
        return np.where(history[:, 0] == 3, -receipt, receipt)
    return receipt.copy()


def capture(net, tok, ids, data, device):
    train = collect(net, tok, ids, device, data["history"])
    result = {"history" + k[0].upper() + k[1:]: v for k, v in train.items()}
    mem = CaseMemory(
        train["key"], train["state"], data["historyIndex"], data["receipt"]
    ).to(device)
    result["axis"] = mem.axis.cpu().numpy().copy()
    rows = []
    for i, mode in enumerate(MODES):
        mem.replace(labels(data["receipt"], data["historyIndex"], i))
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
    n = 7058 + j
    dest = out / src.file(n, name).name
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    data = src.io.load(root / src.DEST.name, src.PINS[7057])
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
    allowed = {k: data[k] for k in ("history", "historyIndex", "receipt", "prompt")}
    allowed["index"] = data["index"][:, :2]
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
            "sources": [src.PINS[x] for x in (7057, 6899 + j)],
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
                "paired": 896,
                "history": 128,
                "ordinary": 2 * len(ORDINARY),
            },
            "forwardTokens": {
                "paired": 7 * int(raw["tokens"].sum()),
                "history": int(raw["historyTokens"].sum()),
                "ordinary": 2 * sum(len(tok(p).input_ids) for p in ORDINARY),
            },
            "layout": "History key and answer states are from one paired pass. Test scores and logits by disabled, fixed exchange, history write, full inversion, restored, group 3 inversion, restored. Stage, ticket, display, A/B for logits. Queries only expose group and language. Keys and base states are pre-write.",
        },
        raw,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(x) for x in sys.argv[2:5]), *sys.argv[5:])
