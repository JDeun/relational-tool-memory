"""R7082/R7083. Fixed answer direction with single or combined memory scores."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_failure_log_read as checkpoint
import rtm_repair_unique_data as src
import torch
from rtm_repair_axisprobe_run import direction
from rtm_repair_iodelta_layer import DeltaMemory
from rtm_repair_iodelta_run import body_mask, collect, measure, paired_batches


def assignment(receipt, history, group, stage):
    if stage not in range(11):
        raise ValueError("Unknown write stage")
    if stage == 9:
        return np.where(history[:, 0] == 2, -receipt, receipt), (group == 2).astype(int)
    state = (stage - 1) % 4 if 1 <= stage <= 8 else 0
    signs = np.array([[1, 1], [-1, -1], [-1, 1], [1, -1]])[state]
    return signs[history[:, 3]] * receipt, np.full(len(group), state)


class Combined(DeltaMemory):
    def __init__(self, parts, state, index, receipt, beta, axis):
        super().__init__(parts, state, index, receipt)
        if beta.shape != (8, 3, 7) or axis.shape != self.axis.shape[1:]:
            raise ValueError("Expected held-out weights and one fixed answer direction")
        self.register_buffer(
            "coef", torch.as_tensor(beta[:, 1, 1:5], dtype=torch.double)
        )
        self.axis.copy_(axis)
        self.visible = None

    def forward(self, parts, state, route, mode):
        if mode in (0, 1):
            return super().forward(parts, state, route, mode)
        if mode != 2 or self.visible is None or self.visible.shape != (len(state),):
            raise ValueError("Expected character feature for each request")
        _, scores = super().forward(parts, state, route, 0)
        g = route[:, 0]
        features = torch.cat((scores, self.visible[:, None]), 1)
        z = (features * self.coef[g]).sum(-1)
        step = 0.02 * torch.tanh(z / 2)[:, None] * self.axis[g]
        edited = state.double() + state.double().norm(
            dim=-1, keepdim=True
        ) * torch.stack([step, -step], 1)
        return edited.to(state.dtype), scores


def requests(net, tok, ids, device, prompts, scope, visible, mem, mode):
    if prompts.shape != (256, 2) or scope.shape != (256, 2) or visible.shape != (256,):
        raise ValueError("Invalid request layout")
    arrays = {}
    lengths = np.zeros_like(prompts, dtype=np.int64)
    for idx, batch in paired_batches(tok, prompts):
        if lengths[idx].any():
            raise ValueError("Repeated prompt")
        mask = body_mask(tok, prompts[idx].ravel(), batch)
        route = torch.as_tensor(scope[idx], device=device)
        mem.visible = torch.as_tensor(visible[idx], device=device)
        fields = measure(net, ids, batch.to(device), mask.to(device), route, mem, mode)
        for name, val in fields.items():
            if name not in arrays:
                arrays[name] = np.empty((len(prompts), *val.shape[1:]), dtype=val.dtype)
            arrays[name][idx] = val
        lengths[idx] = batch.size(1)
    if not lengths.all():
        raise ValueError("Missing prompt")
    return {**arrays, "tokens": lengths}


@torch.no_grad()
def capture(net, tok, ids, data, device):
    hist = collect(net, tok, ids, device, data["history"])
    result = {"history" + k[0].upper() + k[1:]: v for k, v in hist.items()}
    head = net.lm_head.weight[ids].detach().float()
    gain = net.model.language_model.norm(torch.ones_like(head[:1]))[0].float()
    fixed = direction(head, gain).cpu()
    memory = Combined(
        hist["parts"],
        hist["state"],
        data["historyIndex"],
        data["receipt"],
        data["beta"],
        fixed,
    ).to(device)
    result.update(
        head=head.cpu().numpy(),
        gain=gain.cpu().numpy(),
        axis=memory.axis.cpu().numpy().copy(),
    )
    rows = []
    for stage in range(11):
        receipt, which = assignment(
            data["receipt"], data["historyIndex"], data["index"][:, 0], stage
        )
        memory.replace(receipt)
        h = data["character"][which, np.arange(256)]
        mode = 0 if stage == 0 else (1 if stage <= 4 else 2)
        row = requests(
            net, tok, ids, device, data["prompt"], data["index"], h, memory, mode
        )
        for key in ("parts", "state", "tokens"):
            if stage and not np.array_equal(rows[0][key], row[key]):
                raise ValueError("Input state changed before writing")
        rows.append(row)
        print("prompt", stage, flush=True)
    for key in rows[0]:
        result[key] = (
            rows[0][key]
            if key in ("parts", "state", "tokens")
            else np.stack([r[key] for r in rows])
        )
    return result


@torch.no_grad()
def general(net, tok, device, text):
    rows = []
    for s in text:
        x = tok(str(s), return_tensors="pt").input_ids.to(device)
        rows.append(
            net(input_ids=x, use_cache=False, logits_to_keep=1)
            .logits[0, -1]
            .float()
            .cpu()
        )
    return torch.stack(rows)


def run(name, path, root, out, device="cuda"):

    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    start = perf_counter()
    j = src.MODELS.index(name)
    n = 7082 + j
    dest = out / src.file(n, name).name
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    data = src.io.load(root / src.DEST.name, src.PINS[7081])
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
    original = general(net, tok, device, data["general"])
    allowed = {
        k: data[k]
        for k in ("history", "historyIndex", "receipt", "prompt", "character")
    }
    allowed["index"] = data["index"][:, :2]
    allowed["beta"] = data["beta"][j]
    raw = capture(net, tok, ids, allowed, device)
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
    src.io.save(
        dest,
        {
            "run": n,
            "registration": src.REG,
            "sources": [src.PINS[x] for x in (7081, 6899 + j)],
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
                "paired": 11 * 512,
                "history": 128,
                "ordinary": 2 * len(data["general"]),
            },
            "forwardTokens": {
                "paired": 11 * int(raw["tokens"].sum()),
                "history": int(raw["historyTokens"].sum()),
                "ordinary": 2
                * sum(len(tok(str(p)).input_ids) for p in data["general"]),
            },
            "layout": "Disabled, difference score write (clean, full, variant 0 and variant 1 inverted), combined write (same four states), combined group 2 inverted, combined restored. Same answer axis. Bypass on 24 English/Korean questions.",
        },
        raw,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(x) for x in sys.argv[2:5]), *sys.argv[5:])
