"""R7436–37. Freeze two detached records before exposing the model to a new request."""

import json
import sys
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_failure_log_read as checkpoint
import rtm_repair_apimemo_data as src
import rtm_repair_apimemo_layer as layer
import torch
from rtm_repair_apimemo_layer import WIDTH
from rtm_repair_tagbank_run import batches
from rtm_repair_unique_run import general


def part(tok, t, first=False):
    return list(tok(str(t), add_special_tokens=first).input_ids)


def encode_records(tok, history):
    if history.shape != (32, 2, 3):
        raise ValueError("Expected two historical inputs per pair")
    special = []
    for t in (" ", "?", "\n"):
        v = part(tok, t)
        if len(v) != 1 or tok.decode(v) != t or v[0] in special:
            raise ValueError(f"Need one reversible token for {t!r}")
        special.append(v[0])
    pad, unknown, end = special
    values = np.empty((32, 2, 3, WIDTH), dtype=np.int64)
    records = []
    for i, j in np.ndindex(32, 2):
        x = history[i, j, 0]
        left = part(tok, "F" + x + " = ", True)
        for key in range(3):
            ids = part(tok, history[i, j, key]) if key else [unknown]
            if not 1 <= len(ids) <= WIDTH:
                raise ValueError("Result does not fit fixed slot")
            values[i, j, key] = [pad] * (WIDTH - len(ids)) + ids
            records.append(left + values[i, j, key].tolist() + [end])
    return records, values


def prompts(tok, runs, rows, values):
    if not np.array_equal(rows, list(np.ndindex(32, 2, 2))):
        raise ValueError("Changed language or display order")
    texts = []
    loc = []
    for i, lang, rev in rows:
        (x, _, _), (y, _, _), (q, a, b) = runs[i]
        if rev:
            a, b = b, a
        ids = part(tok, "F" + x + " = ", True)
        start = len(ids)
        ids += values[i, 0, 0].tolist() + part(tok, "\n") + part(tok, "F" + y + " = ")
        second = len(ids)
        ids += values[i, 1, 0].tolist()
        loc.append((start, second, len(ids)))
        ids += part(tok, "\n") + part(
            tok,
            "같은 함수에서 다음 호출의 반환값을 고르세요.\n"
            if lang
            else "Choose the return value of the same function.\n",
        )
        ids += (
            part(tok, "F" + q)
            + part(tok, "\nA. ")
            + part(tok, a)
            + part(tok, "\nB. ")
            + part(tok, b)
        )
        ids += part(tok, "\n정답 (A 또는 B):" if lang else "\nAnswer (A or B):")
        texts.append(ids)
    if not np.array_equal(list(map(len, texts[::2])), list(map(len, texts[1::2]))):
        raise ValueError("Unbalanced displays")
    return texts, np.asarray(loc)


@torch.no_grad()
def archive(net, blocks, device, records):
    width = net.lm_head.weight.shape[1]
    content = torch.empty((192, WIDTH, width), device=device, dtype=torch.float32)
    ends = torch.empty((192, width), device=device, dtype=torch.float32)
    lengths = np.array(list(map(len, records)))
    saved = np.full((192, lengths.max()), -1, dtype=np.int64)
    for rows, tokens in batches(records):
        seen = set()
        saved[rows, : tokens.shape[1]] = tokens.numpy()

        def hook(idx, seen=seen, tokens=tokens, rows=rows):
            def read(module, args):
                h = args[0]
                if (
                    idx in seen
                    or h.shape[:2] != tokens.shape
                    or h.dtype != torch.float32
                ):
                    raise ValueError("Unexpected record state")
                seen.add(idx)
                if idx:
                    ends[rows] = h[:, -1]
                else:
                    content[rows] = h[:, -WIDTH - 1 : -1]

            return read

        with ExitStack() as stack:
            for i, block in enumerate(blocks):
                stack.enter_context(block.register_forward_pre_hook(hook(i)))
            net(input_ids=tokens.to(device), use_cache=False, logits_to_keep=1)
        if seen != {0, 1}:
            raise ValueError("Incomplete record")
    states = content.view(32, 2, 3, WIDTH, width)
    last = ends.view(32, 2, 3, width)
    bank = layer.RecordBank(
        states[:, :, 1:].contiguous(), last[:, :, 1:] - last[:, :, :1]
    )
    return bank, saved, lengths


@torch.no_grad()
def capture(net, tok, ids, device, d):
    model = net.model.language_model
    levels = [1, len(model.layers) // 4]
    if (
        not 1
        < levels[1]
        < getattr(model, "first_kv_shared_layer_idx", len(model.layers))
    ):
        raise ValueError("Unexpected shared layer")
    blocks = [model.layers[k] for k in levels]
    records, values = encode_records(tok, d["runs"][:, :2])
    bank, saved, lengths = archive(net, blocks, device, records)
    texts, loc = prompts(tok, d["runs"], d["rows"], values)
    tokens = np.array(list(map(len, texts)))
    spec = layer.design()
    inputs = np.full((25, 128, tokens.max()), -1, dtype=np.int64)
    logits = np.empty((25, 128, 2), np.float32)
    checks = np.empty((25, 128, 3), np.float32)
    batches_cpu = list(batches(texts))
    for c, condition in enumerate(spec):
        for rows, base in batches_cpu:
            x = base.numpy().copy()
            items = d["rows"][rows, 0]
            if condition[0]:
                for slot, key in enumerate(condition[3:]):
                    col = loc[rows, slot, None] + np.arange(WIDTH)
                    x[np.arange(len(rows))[:, None], col] = values[items, slot, key]
            inputs[c, rows, : x.shape[1]] = x
            out, trace = layer.apply(
                net,
                torch.as_tensor(x, device=device),
                ids,
                blocks,
                torch.as_tensor(loc[rows], device=device),
                bank,
                torch.as_tensor(items, device=device),
                condition,
            )
            logits[c, rows] = out.cpu().numpy()
            checks[c, rows] = trace.cpu().numpy()
        print("stage", c, flush=True)
    return {
        "logits": logits,
        "checks": checks,
        "inputs": inputs,
        "tokens": tokens,
        "loc": loc,
        "values": values,
        "records": saved,
        "recordLengths": lengths,
        "spec": spec,
        "levels": np.array(levels),
    }


@torch.no_grad()
def run(name, path, root, out, device="cuda"):
    data_id = 7435
    start = perf_counter()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    j = src.MODELS.index(name)
    n = data_id + 1 + j
    dest = out / src.file(n, name).name
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    d = src.io.load(root / src.DEST.name, src.PINS[data_id])
    prior = root / f"rtm-autoresearch-{6899 + j}-prefix-repair-dispatch-{name}.json"
    src.io.load(prior, src.PINS[6899 + j])
    info = json.loads(prior.read_text())
    net, tok, rev, mapped = checkpoint.reader(name, path, out)
    ids, prefix = checkpoint.alternatives(tok)
    if (
        net.training
        or any(t.requires_grad for t in net.parameters())
        or rev != info["revision"]
        or ids != info["ids"]
    ):
        raise ValueError("Unexpected model")
    net.to(device)
    versions = [t._version for t in net.parameters()]
    before = general(net, tok, device, d["general"])
    raw = capture(net, tok, ids, device, d)
    after = general(net, tok, device, d["general"])
    raw.update(
        ordinaryError=(before - after).abs().amax(-1).numpy(),
        ordinaryFirst=before.argmax(-1).numpy(),
        ordinaryLast=after.argmax(-1).numpy(),
    )
    if versions != [t._version for t in net.parameters()] or not all(
        np.isfinite(x).all() for x in raw.values()
    ):
        raise ValueError("Changed model or nonfinite trace")
    src.io.save(
        dest,
        {
            "run": n,
            "registration": src.REG,
            "sources": [src.PINS[k] for k in (data_id, 6899 + j)],
            "name": name,
            "device": device,
            "hardware": torch.cuda.get_device_name() if device == "cuda" else "CPU",
            "revision": rev,
            "ids": ids,
            "prefix": prefix,
            "mapped": mapped,
            "torch": str(torch.__version__),
            "seconds": perf_counter() - start,
            "forwardRows": {"paired": 25 * 128, "records": 192, "ordinary": 48},
            "forwardTokens": {
                "records": int(raw["recordLengths"].sum()),
                "paired": 25 * int(raw["tokens"].sum()),
                "ordinary": 2 * sum(len(tok(str(t)).input_ids) for t in d["general"]),
            },
            "layout": "Each recorded source uses F(x), one padded result and a delimiter. spec columns: text, individual, pool, first and second receipt keys. 0 means absent. Prompts and sources padded with -1 after inference. checks: L2 displacement per slot and at delimiter.",
        },
        raw,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(s) for s in sys.argv[2:5]), *sys.argv[5:])
