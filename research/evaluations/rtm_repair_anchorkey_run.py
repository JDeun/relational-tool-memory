"""R6977/78. Bind archived content keys before reading a bilingual request."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_repair_anchorkey_layer as layer
import rtm_repair_canary_run as source
import rtm_repair_dispatch_data as parent
import rtm_repair_slotread_run as before
import torch
from rtm_repair_canary_layer import rows


def keep_last(net, tokens, through):
    # Integer slicing can drop the earlier positions in Gemma's shared blocks.
    model = net.model.language_model
    if through >= getattr(model, "first_kv_shared_layer_idx", len(model.layers)):
        return torch.tensor([tokens.shape[1] - 1], device=tokens.device)
    return 1


@torch.no_grad()
def archive(net, tok, texts, device):
    if texts.shape != (8,):
        raise ValueError("Missing archive")
    block = before.prev.base.block(net)
    layer = net.model.language_model.layers[block]
    means = [None] * 8
    lengths = np.zeros(8, dtype=np.int64)
    for idx, batch in before.checkpoint.batches(tok, texts):
        tokens = batch.to(device)
        captured = []

        def observe(mod, args, tokens=tokens, captured=captured):
            x = args[0]
            if x.shape[:2] != tokens.shape:
                raise ValueError("Missing archive positions")
            mask = torch.ones_like(tokens, dtype=torch.bool)
            if tok.bos_token_id is not None:
                mask[:, 0] = tokens[:, 0] != tok.bos_token_id
            if not mask.any(1).all():
                raise ValueError("Empty archive")
            captured.append(
                (x.float() * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)
            )

        with layer.register_forward_pre_hook(observe):
            net(
                input_ids=tokens,
                use_cache=False,
                logits_to_keep=keep_last(net, tokens, block),
            )
        if len(captured) != 1 or lengths[idx].any():
            raise ValueError("Expected one archive read")
        lengths[idx] = batch.shape[1]
        for j, mean in zip(idx, captured[0], strict=True):
            means[j] = mean
    if not lengths.all():
        raise ValueError("Incomplete archive")
    return torch.stack(means), lengths


@torch.no_grad()
def capture(net, tok, ids, prompts, device, adapter, ledger, mode):
    block = before.prev.base.block(net)
    layers = net.model.language_model.layers
    raw = {}
    lengths = np.zeros(len(prompts), dtype=np.int64)

    def batch(idx, tokens):
        loc = source.positions(tok, prompts[idx], tokens).to(device)
        tokens = tokens.to(device)
        seq = torch.arange(len(idx), device=device)
        record = {}

        def write(mod, args):
            x = args[0]
            if "Change" in record or x.shape[:2] != tokens.shape:
                raise ValueError("Unexpected write locations")
            original = x[seq[:, None], loc]
            norm = original.float().norm(dim=-1, keepdim=True)
            values = (original.float() + norm * ledger(idx, adapter, mode)).to(x.dtype)
            change = (values.float() - original.float()).norm(dim=-1) / norm[..., 0]
            record["StatusChange"] = change[:, :2]
            record["Change"] = change[:, 2]
            result = x.clone()
            result[seq[:, None], loc] = values
            return (result, *args[1:])

        def observe(mod, args):
            if "Plane" in record or args[0].shape[:2] != tokens.shape:
                raise ValueError("Unexpected observation or missing request span")
            h = args[0][seq, loc[:, 2]].float()
            record["Plane"] = torch.nn.functional.normalize(h, dim=-1) @ ledger.axes.T

        with (
            layers[block].register_forward_pre_hook(write),
            layers[block + 2].register_forward_pre_hook(observe),
        ):
            out = net(
                input_ids=tokens,
                use_cache=False,
                logits_to_keep=keep_last(net, tokens, block + 2),
            )
        if set(record) != {"StatusChange", "Change", "Plane"}:
            raise ValueError("Missing write or observation")
        record["Logits"] = out.logits[:, -1, ids].float()
        return {k: v.cpu().numpy() for k, v in record.items()}

    for idx, tokens in before.checkpoint.batches(tok, prompts):
        if lengths[idx].any():
            raise ValueError("Repeated prompt")
        lengths[idx] = tokens.shape[1]
        for k, val in batch(idx, tokens).items():
            if k not in raw:
                raw[k] = np.empty((len(prompts), *val.shape[1:]), dtype=val.dtype)
            raw[k][idx] = val
    if not lengths.all():
        raise ValueError("Missing prompt")
    status, request = ledger.bounds(mode, adapter)
    if (
        raw["StatusChange"].max() > status + 1e-6
        or raw["Change"].max() > request + 1e-6
    ):
        raise ValueError("Excessive relative change")
    return raw, lengths


def measure(net, tok, ids, data, device, adapter, tic):
    means, counts = archive(net, tok, data["archive"], device)
    ledger = layer.KeyMemory(adapter.unit, means).to(device)
    out = {
        "archiveTokens": counts,
        "means": means.cpu().numpy(),
        "keys": ledger.keys.cpu().numpy(),
        "axes": ledger.axes.cpu().numpy(),
    }
    signs = rows(64, data["receipt"])
    np.testing.assert_array_equal(signs, rows(64))
    assignments = layer.displayed(data["pair"])
    prompts = data["prompt"].ravel()
    for mode in layer.MODES:
        repeat = 1 if mode in ("keyOnly", "blank") else 8
        ledger.load(signs[:: 8 // repeat].copy())
        ledger.bind(np.repeat(assignments, repeat, axis=0))
        raw, lengths = capture(
            net, tok, ids, np.repeat(prompts, repeat), device, adapter, ledger, mode
        )
        out.setdefault("promptTokens", lengths[::repeat].copy())
        np.testing.assert_array_equal(lengths, np.repeat(out["promptTokens"], repeat))
        out.update({mode + k: v for k, v in raw.items()})
        print(mode, round(perf_counter() - tic, 2), flush=True)

    i = np.arange(64)
    first = i * 16 + i % 8
    selected = np.column_stack([first, first ^ 14]).ravel()
    ledger.load(signs[selected])
    ledger.bind(assignments)
    snapshots = []
    for step in range(4):
        if step == 1:
            ledger.bind(assignments[:, ::-1].copy())
        elif step == 2:
            ledger.bind(assignments)
            ledger.replace(-signs[selected, 2])
        elif step == 3:
            ledger.replace(signs[selected, 2])
        raw, lengths = capture(net, tok, ids, prompts, device, adapter, ledger, "full")
        np.testing.assert_array_equal(lengths, out["promptTokens"])
        raw["State"] = ledger.record.cpu().numpy().copy()
        raw["Key"] = ledger.binding.cpu().numpy().copy()
        snapshots.append(raw)
    for k in snapshots[0]:
        out["physical" + k] = np.stack([s[k] for s in snapshots])
    return out


def run(name, path, root, out, device="cuda"):
    import rtm_repair_anchorkey_data as src
    from rtm_trust_local_qwen import ORDINARY

    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    tic = perf_counter()
    j = src.MODELS.index(name)
    n = 6977 + j
    dest = out / src.file(n, name).name
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    data = src.io.load(root / src.DEST.name, src.PINS[6976])
    p = root / parent.file(6899 + j, name).name
    old = src.io.load(p, src.PINS[6899 + j])
    meta = json.loads(p.read_text())
    net, tok, rev, mapped = before.checkpoint.reader(name, path, out)
    ids, prefix = before.checkpoint.alternatives(tok)
    block = before.prev.base.block(net)
    if (
        net.training
        or any(p.requires_grad for p in net.parameters())
        or rev != meta["revision"]
        or ids != meta["ids"]
        or block != meta["block"]
        or data["prompt"].shape != (64, 2)
    ):
        raise ValueError("Changed model or prompts")
    net.to(device)
    adapter = before.StatusAdapter(old["coef"], parent.SCALE[j]).to(device)
    np.testing.assert_array_equal(adapter.unit.cpu().numpy(), old["unit"])
    versions = [p._version for p in net.parameters()]
    original = before.ordinary(net, tok, device)
    result = measure(net, tok, ids, data, device, adapter, tic)
    after = before.ordinary(net, tok, device)
    result.update(
        ordinaryError=(original - after).abs().amax(-1).numpy(),
        ordinaryFirst=original.argmax(-1).numpy(),
        ordinaryLast=after.argmax(-1).numpy(),
    )
    if versions != [p._version for p in net.parameters()] or not all(
        np.isfinite(x).all() for x in result.values()
    ):
        raise ValueError("Parameter mutation or nonfinite state")
    counts = {m: len(result[m + "Logits"]) for m in layer.MODES}
    counts["physical"] = 4 * len(result["promptTokens"])
    tokens = {
        m: int(result["promptTokens"].sum()) * (size // 128)
        for m, size in counts.items()
    }
    counts.update(archive=8, ordinary=2 * len(ORDINARY))
    tokens.update(
        archive=int(result["archiveTokens"].sum()),
        ordinary=2 * sum(len(tok(p).input_ids) for p in ORDINARY),
    )
    src.io.save(
        dest,
        {
            "run": n,
            "registration": src.REG,
            "sources": [src.PINS[x] for x in (6976, 6899 + j)],
            "name": name,
            "block": block,
            "read": block + 2,
            "ids": ids,
            "prefix": prefix,
            "revision": rev,
            "device": device,
            "mapped": mapped,
            "torch": str(torch.__version__),
            "hardware": torch.cuda.get_device_name() if device == "cuda" else "CPU",
            "seconds": perf_counter() - tic,
            "forwardRows": counts,
            "forwardTokens": tokens,
            "layout": "Flat ticket, order, d, u, z. Key-only and blank omit d,u,z. Plane two blocks after write. StatusChange for each candidate and Change for request are relative norms. Physical steps original, keys reversed, only z reversed, restored. Token counts include any BOS excluded from archive means.",
        },
        result,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(x) for x in sys.argv[2:5]), *sys.argv[5:])
