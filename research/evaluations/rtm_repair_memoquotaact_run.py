"""Train a receipt memory and a matched output projection, then choose both fields."""

import json
import sys
from contextlib import contextmanager, nullcontext
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_repair_memoquotaact_data as p
import torch
from rtm_repair_memolane_data import forced
from rtm_repair_memolane_env import TOKENS, prefix
from rtm_repair_memoquotaact_layer import Memory, intervention
from torch.nn import functional as F


def encode(tok, view):
    def part(s, first=False):
        return list(tok(s, add_special_tokens=first).input_ids)

    symbols = ["?", "0", *[str(i) for i in range(1, 9)]]
    ids = [part(s) for s in symbols]
    if any(
        len(t) != 1 or tok.decode(t) != s for t, s in zip(ids, symbols, strict=True)
    ):
        raise ValueError("Need single digits")
    markers = np.array(ids).flatten()
    lanes = [part(lane)[0] for lane in TOKENS]
    if len({*markers, *lanes}) != len(markers) + 2:
        raise ValueError("Unusable field tokens")
    head = part(
        "Checks: past preferred 7, current other 8, current preferred 6, history reversed. 1=yes, 0=no.\nRecords: ",
        True,
    )
    gap = part("\n")
    if len(gap) != 1:
        raise ValueError("Need one separator")
    pos = np.arange(len(head), len(head) + 4)
    prompts = []
    for site, transport, preferred in zip(
        view["site"], view["transport"], view["preferred"], strict=True
    ):
        prompt = part(
            f"\nPrefer {preferred}. Maximize accepted quantity (1 to 8) minus 3 for using the other lane.\n"
        )
        root = prefix(str(transport), str(site))
        prompts.append(
            [
                prompt + part(root + s)
                for s in ["", *(forced(str(transport), lane) for lane in TOKENS)]
            ]
        )
    # Lengths are from the public schema for both candidate paths. The
    # quantity prompt is indexed by the lane actually selected at test.
    width = max(len(r) for row in prompts for r in row)
    tokens = np.asarray(
        [
            [head + [int(markers[0])] * 4 + gap * (width - len(r)) + r for r in row]
            for row in prompts
        ],
        np.int64,
    )
    return {
        "tokens": tokens,
        "positions": pos,
        "markers": markers,
        "laneIDs": np.array(lanes),
        "amountIDs": markers[2:],
    }


@contextmanager
def output_projection(net, memory, receipts):
    # Same four learned vectors. No edits in the frozen transformer.
    change = memory(receipts).mean(1)
    fired = []

    def apply(mod, args):
        h = args[0]
        if fired or h.ndim != 3 or h.shape[0] != len(change):
            raise ValueError("Unexpected output projection")
        fired.append(1)
        value = h[:, -1].float()
        scale = value.square().mean(-1, keepdim=True).sqrt()
        updated = h.clone()
        updated[:, -1] = (value + 0.3 * scale * change).to(h.dtype)
        return (updated, *args[1:])

    with net.lm_head.register_forward_pre_hook(apply):
        yield
    if not fired:
        raise ValueError("Missing projection")


def edit(net, mem, block, x, pos, key, arm, markers):
    if arm == "external":
        return x, output_projection(net, mem, key)
    if arm == "off":
        return x, nullcontext()
    if arm == "text":
        x = x.clone()
        rows = torch.arange(len(x), device=x.device)[:, None]
        x[rows, pos] = markers[1 + (key[:, :4] > 0).long()]
        return x, nullcontext()
    if arm not in p.ARMS:
        raise ValueError("Unknown memory path")
    key = key.clone()
    if arm == "noPast":
        key[:, 0] = 0
    if arm == "noProbe":
        key[:, 2] = 0
    if arm in ("flipPast", "restore"):
        saved = key[:, 0].clone()
        key[:, 0].neg_()
        if arm == "restore":
            key[:, 0] = saved
    drop = {"noJoint": "joint", "noIndividuals": "individual"}.get(arm)
    return x, intervention(mem, key, block, pos, drop=drop)


def field(net, mem, block, e, indices, arm, first=None):
    task = 0 if first is None else first + 1
    x = e["tokens"][indices, task]
    loc = e["positions"] if arm == "text" else e.get("writePositions", e["positions"])
    pos = loc[None].expand(len(x), -1)
    key = e["keys"][indices]
    x, context = edit(net, mem, block, x, pos, key, arm, e["markers"])
    ids = e["laneIDs"] if first is None else e["amountIDs"]
    with context:
        return (
            net(input_ids=x, use_cache=False, logits_to_keep=1)
            .logits[:, -1]
            .index_select(1, ids)
            .float()
        )


def fit(net, mem, block, e, arm):
    opt = torch.optim.AdamW(mem.parameters(), lr=0.02, weight_decay=0)
    trace = []
    for j, index in enumerate(e["steps"]):
        task = int(e["task"][j])
        if (index >= 64).any():
            raise ValueError("Training outside north")
        target = e["train"][index]
        opt.zero_grad(set_to_none=True)
        logits = field(
            net, mem, block, e, index, arm, None if not task else target[:, 0]
        )
        ce = F.cross_entropy(logits, target[:, task] - task, reduction="none")
        loss = (ce * e["mass"][index].float() * 64).mean()
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(
            mem.parameters(), 1.0, error_if_nonfinite=True
        )
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite loss")
        opt.step()
        trace.append((loss.item(), grad.item()))
        if (j + 1) % 16 == 0:
            print(arm, "step", j + 1, flush=True)
    return np.array(trace)


@torch.no_grad()
def general(net, tok, questions, device):
    # Group only by public input length and compare disabled model forwards.
    by_length = {}
    for i, q in enumerate(questions):
        seq = tok(str(q), add_special_tokens=True).input_ids
        by_length.setdefault(len(seq), []).append((i, seq))
    out = None
    for batch in by_length.values():
        for offset in range(0, len(batch), 8):
            idx, seq = zip(*batch[offset : offset + 8], strict=True)
            x = torch.tensor(seq, device=device)
            logits = (
                net(input_ids=x, use_cache=False, logits_to_keep=1)
                .logits[:, -1]
                .float()
                .cpu()
                .numpy()
            )
            if out is None:
                out = np.empty((len(questions), logits.shape[-1]), np.float32)
            out[list(idx)] = logits
    return out


@torch.no_grad()
def predict(net, mems, block, e):
    lane = np.zeros((64, len(p.ARMS), 2), np.float32)
    qty = np.zeros((64, len(p.ARMS), 8), np.float32)
    elapsed = []
    for j, arm in enumerate(p.ARMS):
        start = perf_counter()
        model = mems[int(arm == "external")]
        for offset in range(0, 64, 8):
            idx = torch.arange(64 + offset, 72 + offset, device=e["keys"].device)
            choice = field(net, model, block, e, idx, arm)
            amount = field(net, model, block, e, idx, arm, choice.argmax(1))
            lane[offset : offset + 8, j] = choice.cpu().numpy()
            qty[offset : offset + 8, j] = amount.cpu().numpy()
        elapsed.append(perf_counter() - start)
    pred = np.stack([lane.argmax(-1), qty.argmax(-1) + 1], -1)
    restored = max(np.abs(v[:, 0] - v[:, 8]).max() for v in (lane, qty))
    return {
        "pred": pred,
        "laneLogits": lane,
        "amountLogits": qty,
        "restoreError": np.array(restored),
        "testSeconds": np.array(elapsed),
    }


def experiment(
    net, tok, view, device, memory_type=Memory, placement=None, *, seed=p.SEED
):
    arrays = encode(tok, view)
    if placement is not None:
        arrays["writePositions"] = placement(arrays)
    entries = {
        **arrays,
        **{k: view[k] for k in ("keys", "train", "mass", "steps", "task")},
    }
    e = {k: torch.as_tensor(v, device=device) for k, v in entries.items()}
    layers = net.model.language_model.layers
    block = layers[len(layers) // 3]
    width = net.lm_head.weight.shape[1]
    before = general(net, tok, view["general"], device)
    state = {}
    trace = []
    times = []
    mems = []
    for arm in ("slot", "external"):
        torch.manual_seed(seed)
        mem = memory_type(width).to(device)
        start = perf_counter()
        trace.append(fit(net, mem, block, e, arm))
        times.append(perf_counter() - start)
        for k, v in mem.state_dict().items():
            state[arm + "_" + k] = v.detach().cpu().numpy().copy()
        mems.append(mem.eval())
    print("training complete", flush=True)
    outcome = predict(net, mems, block, e)
    after = general(net, tok, view["general"], device)
    diff = np.max(abs(before - after), axis=-1)
    trace = np.stack(trace)
    return dict(
        **state,
        **arrays,
        **outcome,
        loss=trace[..., 0],
        grad=trace[..., 1],
        keys=view["keys"][64:],
        steps=view["steps"],
        task=view["task"],
        trainSeconds=np.array(times),
        generalMax=diff,
        generalError=np.array(diff.max()),
        layer=np.array(len(layers) // 3),
    )


def run(
    name,
    path,
    root,
    out,
    device="cuda",
    *,
    source=p,
    base=8041,
    memory_type=Memory,
    placement=None,
    collect=experiment,
):
    import rtm_failure_log_read as checkpoint

    start = perf_counter()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    j = source.MODELS.index(name)
    n = base + 1 + j
    dest = out / source.file(n, name).name
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    view = source.public(source.io.load(root / source.DEST.name, source.PINS[base]))
    dispatch = root / f"rtm-autoresearch-{6899 + j}-prefix-repair-dispatch-{name}.json"
    source.io.load(dispatch, source.PINS[6899 + j])
    reference = json.loads(dispatch.read_text())
    net, tok, rev, mapped = checkpoint.reader(name, path, out)
    if (
        net.training
        or any(t.requires_grad for t in net.parameters())
        or reference["name"] != name
        or reference["revision"] != rev
    ):
        raise ValueError("Unexpected backbone")
    net.to(device)
    params = list(net.parameters())
    versions = [t._version for t in params]
    raw = collect(net, tok, view, device, memory_type, placement, seed=source.SEED)
    if (
        versions != [t._version for t in params]
        or any(t.grad is not None for t in params)
        or not all(np.isfinite(x).all() for x in raw.values() if x.dtype.kind == "f")
    ):
        raise ValueError("Changed model or invalid trace")
    source.io.save(
        dest,
        {
            "run": n,
            "registration": source.REG,
            "sources": [source.PINS[base], source.PINS[6899 + j]],
            "name": name,
            "revision": rev,
            "mapped": mapped,
            "arms": source.ARMS,
            "device": device,
            "hardware": torch.cuda.get_device_name() if device == "cuda" else "CPU",
            "torch": str(torch.__version__),
            "seconds": perf_counter() - start,
            "seed": source.SEED,
            "layout": getattr(
                source,
                "CAPTURE_LAYOUT",
                "Train on north only, equal memory and projection parameter counts and ordered batches. Test southern actions by case, arm, constrained lane then constrained amount conditioned on the generated lane. Both state dicts, logits, gradients, disabled general prompt differences and schedules retained.",
            ),
        },
        raw,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(s) for s in sys.argv[2:5]), *sys.argv[5:])
