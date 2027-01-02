"""R7073/74. Isolate the write direction on identical fresh requests."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_failure_log_read as checkpoint
import rtm_repair_axisprobe_data as src
import torch
from rtm_repair_iodelta_layer import DeltaMemory
from rtm_repair_iodelta_run import collect, labels


def assignments(receipt, index, stage):
    if stage not in range(13):
        raise ValueError("Unknown write stage")
    if stage in (8, 9, 11, 12):
        variant = int(stage in (9, 12))
        return np.where(index[:, 3] == variant, -receipt, receipt)
    return labels(receipt, index, stage)


def direction(head, gain):
    if head.shape != (2, gain.numel()) or gain.ndim != 1:
        raise ValueError("Expected two decoder rows and a gain vector")
    step = (head[0].double() - head[1].double()) * gain.double()
    norm = step.norm()
    if not torch.isfinite(norm) or norm < 1e-12:
        raise ValueError("Indistinguishable decoder options")
    return step / norm


@torch.no_grad()
def capture(net, tok, ids, data, device):
    hist = collect(net, tok, ids, device, data["history"])
    result = {"history" + k[0].upper() + k[1:]: v for k, v in hist.items()}
    memory = DeltaMemory(
        hist["parts"], hist["state"], data["historyIndex"], data["receipt"]
    ).to(device)
    head = net.lm_head.weight[ids].detach().float()
    gain = net.model.language_model.norm(torch.ones_like(head[:1]))[0].float()
    fixed = direction(head, gain)
    memory.register_buffer("head_axis", fixed.clone())
    legacy = memory.axis.clone()
    answer = fixed.expand_as(legacy)
    result.update(
        head=head.cpu().numpy(),
        gain=gain.cpu().numpy(),
        axis=answer.cpu().numpy().copy(),
        legacyAxis=legacy.cpu().numpy().copy(),
    )
    for field, idx, n in [
        ("calibration", "calibrationIndex", 2),
        ("prompt", "index", 13),
    ]:
        rows = []
        for stage in range(n):
            memory.replace(assignments(data["receipt"], data["historyIndex"], stage))
            memory.axis.copy_(legacy if stage in (6, 7, 11, 12) else answer)
            # All active conditions write the same input-output relation score.
            row = collect(
                net, tok, ids, device, data[field], data[idx], memory, int(stage > 0)
            )
            for key in ("parts", "state", "tokens"):
                if stage and not np.array_equal(rows[0][key], row[key]):
                    raise ValueError("Input state changed before writing")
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
    n = 7073 + j
    dest = out / src.file(n, name).name
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    data = src.io.load(root / src.DEST.name, src.PINS[7072])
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
            "sources": [src.PINS[x] for x in (7072, 6899 + j)],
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
                "paired": 1664,
                "calibration": 256,
                "history": 128,
                "ordinary": 2 * len(ORDINARY),
            },
            "forwardTokens": {
                "calibration": 2 * int(raw["calibrationTokens"].sum()),
                "paired": 13 * int(raw["tokens"].sum()),
                "history": int(raw["historyTokens"].sum()),
                "ordinary": 2 * sum(len(tok(p).input_ids) for p in ORDINARY),
            },
            "layout": "As R7067, with answer axis instead of legacy axis. Test stages: blank, clean, inverted, clean, group 4 inverted, clean, legacy clean, legacy inverted, variant 0 inverted, variant 1 inverted, clean, legacy variant 0 inverted, legacy variant 1 inverted. Both signed projections are recorded.",
        },
        raw,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(x) for x in sys.argv[2:5]), *sys.argv[5:])
