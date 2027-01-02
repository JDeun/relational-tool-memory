"""R7097/R7098. Write example-specific labels upstream of the query tokens."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_failure_log_read as checkpoint
import rtm_repair_tagbank_data as src
import torch
from rtm_repair_tagbank_layer import TagBank, labels
from rtm_repair_unique_run import general


def markers(tok, ids):
    for text in (" ?", "?"):
        q = tok(text, add_special_tokens=False).input_ids
        if len(q) == 1 and q[0] not in ids:
            return np.array([q[0], *ids])
    raise ValueError("No single-token neutral marker")


def encode(tok, data, tags):
    def part(text, start=False):
        return list(tok(str(text), add_special_tokens=start).input_ids)

    records = [part(x, True) + [tag] for x in data["history"] for tag in tags]
    lines = [part("\n" + x) for x in data["history"]]
    prompts = []
    slots = []
    for n, (g, lng) in enumerate(data["route"]):
        for reverse in (0, 1):
            text = part(data["intro"][lng], True)
            for m, label in enumerate(("A", "B")):
                text += part("\n" + label + ".") + part(
                    " " + data["description"][g, m ^ reverse]
                )
            text += part("\n" + data["context"][lng] + ":")
            found = []
            for e in data["order"][n]:
                text += lines[e]
                found.append(len(text))
                text.append(tags[0])
            text += part("\n" + data["request"][lng] + ":") + part(
                "\n" + data["query"][n]
            )
            found.append(len(text))
            text.append(tags[0])
            text += part("\n" + data["tail"][lng])
            prompts.append(text)
            slots.append(found)
    pos = np.asarray(slots)
    if (
        not np.array_equal(pos[::2], pos[1::2])
        or len(records) != 192
        or len(prompts) != 256
    ):
        raise ValueError("Unaligned marker positions")
    return records, prompts, pos


def batches(tokens):
    groups = {}
    for n, row in enumerate(tokens):
        groups.setdefault(len(row), []).append(n)
    for length, items in sorted(groups.items()):
        for start in range(0, len(items), 8):
            rows = np.asarray(items[start : start + 8])
            x = torch.as_tensor([tokens[r] for r in rows], dtype=torch.long)
            if x.shape != (len(rows), length):
                raise ValueError("Malformed batch")
            yield rows, x


def forward(net, layer, x, positions, mem=None, episodes=None, signs=None, mode=None):
    box = []
    row = torch.arange(len(x), device=x.device)[:, None]

    def intervene(module, args):
        state = args[0]
        if state.shape[:2] != x.shape or state.dtype != torch.float32:
            raise ValueError("Expected full sequence in float32")
        state_at = state[row, positions]
        saved = {"hidden": state_at}
        box.append(saved)
        if mem is None:
            return None
        update, delta, dot = mem(state_at[:, :4], episodes, signs, mode)
        saved["dot"] = dot
        saved["delta"] = delta
        result = state.clone()
        result[row, positions[:, :4]] = update
        return (result, *args[1:])

    with layer.register_forward_pre_hook(intervene):
        result = net(input_ids=x, use_cache=False, logits_to_keep=1).logits[:, -1]
    if len(box) != 1:
        raise ValueError("Missing or repeated layer")
    return box[0], result


def write_block(language_model):
    # An earlier-token edit must reach at least one fresh K/V projection.
    count = len(language_model.layers)
    first_reuse = getattr(language_model, "first_kv_shared_layer_idx", count)
    if not 1 <= first_reuse <= count:
        raise ValueError("No available full-context block")
    return min(count // 2, first_reuse - 1)


@torch.no_grad()
def capture(net, tok, ids, data, device):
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
    memory = TagBank(bank).to(device)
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
    stages = []
    for stage in range(16):
        y = labels(
            stage, data["route"], data["order"], data["receipt"], data["variant"]
        ).reshape(-1, 4)
        mode = "off" if stage <= 6 else ("shared" if stage == 7 else "contextual")
        metrics = {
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
            if 1 <= stage <= 6:
                x[r, loc[:, :4]] = torch.as_tensor(
                    tags[np.where(y[idx] < 0, 2, y[idx])]
                )
            metrics["marker"][idx] = x[r, loc[:, :4]].numpy()
            saved, last = forward(
                net,
                layer,
                x.to(device),
                loc.to(device),
                memory,
                torch.as_tensor(order[idx], device=device),
                torch.as_tensor(y[idx], device=device),
                mode,
            )
            for key in ("dot", "delta"):
                metrics[key][idx] = saved[key].cpu().numpy()
            metrics["logits"][idx] = last[:, ids].float().cpu().numpy()
            if stage == 0:
                hidden[idx] = saved["hidden"].cpu().numpy()
            if stage >= 7 and not np.array_equal(
                hidden[idx], saved["hidden"].cpu().numpy()
            ):
                raise ValueError("Neutral residual changed before the write")
        stages.append(metrics)
        print("prompt", stage, flush=True)
    result["hidden"] = hidden.reshape(128, 2, 5, -1)
    for key in stages[0]:
        result[key] = np.stack([z[key] for z in stages]).reshape(16, 128, 2, -1)
    return result


def run(name, path, root, out, device="cuda"):

    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    start = perf_counter()
    j = src.MODELS.index(name)
    n = 7097 + j
    dest = out / src.file(n, name).name
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    data = src.io.load(root / src.DEST.name, src.PINS[7096])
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
        for k in (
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
    allowed["route"] = data["index"][:, :2].copy()
    allowed["variant"] = data["historyIndex"][:, 3].copy()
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
            "sources": [src.PINS[x] for x in (7096, 6899 + j)],
            "name": name,
            "device": device,
            "hardware": torch.cuda.get_device_name() if device == "cuda" else "CPU",
            "revision": rev,
            "ids": ids,
            "prefix": prefix,
            "mapped": mapped,
            "torch": str(torch.__version__),
            "block": write_block(net.model.language_model),
            "seconds": perf_counter() - start,
            "forwardRows": {
                "paired": 16 * 256,
                "history": 192,
                "ordinary": 2 * len(data["general"]),
            },
            "forwardTokens": {
                "paired": 16 * int(raw["tokens"].sum()),
                "history": int(raw["historyTokens"].sum()),
                "ordinary": 2
                * sum(len(tok(str(p)).input_ids) for p in data["general"]),
            },
            "layout": "Stages 0 neutral, 1-6 native labels, 7 block average, 8-13 individual writes, 14 group 2 alone inverted, 15 restored. Both six-state sweeps use intact, reversed, first reversed, second reversed, first dropped, second dropped. Hidden states before writes at four history tags and query. Bank by episode, neutral/A/B and width.",
        },
        raw,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(x) for x in sys.argv[2:5]), *sys.argv[5:])
