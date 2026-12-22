"""R8087–88. Learn the service relation from the two downstream action losses."""

import sys
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_repair_memotopic_data as p
import torch
from rtm_repair_memolane_data import forced
from rtm_repair_memolane_env import TOKENS, prefix
from rtm_repair_memoquotaact_layer import intervention
from rtm_repair_memoquotaact_run import general, output_projection, run
from rtm_repair_memoquotaseed_run import fingerprint
from rtm_repair_memotopic_features import similarities
from rtm_repair_memotopic_layer import Memory
from torch.nn import functional as F


def encode(tok, v):
    def part(s, start=False):
        return list(tok(str(s), add_special_tokens=start).input_ids)

    symbols = [part(str(i)) for i in range(9)]
    if any(len(t) != 1 for t in symbols) or len(part("\n")) != 1:
        raise ValueError("Unsupported symbols")
    digits = np.array(symbols).ravel()
    lane = np.array([part(s)[0] for s in TOKENS])
    if len(set(lane.tolist() + digits.tolist())) != 11:
        raise ValueError("Ambiguous symbols")
    past = []
    rows = []
    for i, (q, cards, b) in enumerate(
        zip(v["query"], v["cards"], v["keys"], strict=True)
    ):
        s, t = str(v["site"][i]), str(v["transport"][i])
        first = part(
            f"Approval checks (1=yes). Old/new at 7:\n{cards[0]} {b[4]}/{b[5]}\n{cards[1]} {b[6]}/{b[7]}\nRequest: {q}\nPrefer {v['preferred'][i]}. Old 7: ",
            True,
        )
        past.append(len(first))
        gap = part(
            f" Current other 8: {b[1]}. Current preferred 6: {b[2]}.\nMaximize approved quantity (1-8) minus 3 for other lane.\n"
        )
        head = first + [int(digits[int(b[0])])] + gap
        rows.append(
            (
                head,
                [
                    part(prefix(t, s) + suf)
                    for suf in ("", *(forced(t, l) for l in TOKENS))
                ],
            )
        )
    length = max(len(head) + len(end) for head, ends in rows for end in ends)
    tokens = np.array(
        [
            [head + part("\n") * (length - len(head) - len(end)) + end for end in ends]
            for head, ends in rows
        ],
        np.int64,
    )
    return {
        "tokens": tokens,
        "bits": digits[:2],
        "laneIDs": lane,
        "amountIDs": digits[1:],
        "pastPos": np.array(past),
        "writePositions": np.arange(length - 5, length - 1),
    }


def evidence(keys, sim, n):
    delta = sim[:, 0] - sim[:, 1]
    scale = np.sqrt((delta[:n] ** 2).mean(0)).clip(min=1e-6)
    return np.column_stack((keys.astype(np.float32) * 2 - 1, delta / scale)).astype(
        np.float32
    ), scale


def field(net, mem, block, e, ix, arm, lane=None):
    x = e["tokens"][ix, 0 if lane is None else 1 + lane]
    z = e["features"][ix]
    if arm in ("flipPast", "restore"):
        rows = torch.arange(len(ix), device=ix.device)
        positions = e["pastPos"][ix]
        original = x[rows, positions].clone()
        old = z[:, 0].clone()
        z[:, 0] = -old
        x[rows, positions] = e["bits"][(old < 0).long()]
        if arm == "restore":
            z[:, 0] = old
            x[rows, positions] = original
    if arm == "flat":
        z[:, 8:] = 0
    if arm == "external":
        context = output_projection(net, mem, z)
    elif arm == "off":
        context = nullcontext()
    else:
        if arm not in p.ARMS:
            raise ValueError("Unknown arm")
        drop = {"noJoint": "joint", "noIndividuals": "individual"}.get(arm)
        pos = e["writePositions"][None].expand(len(ix), -1)
        context = intervention(mem, z, block, pos, drop)
    ids = e["laneIDs"] if lane is None else e["amountIDs"]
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
        if (index >= len(e["train"])).any() or (index < 0).any():
            raise ValueError("Invalid train row")
        target = e["train"][index]
        task = int(e["task"][j])
        opt.zero_grad(set_to_none=True)
        logits = field(net, mem, block, e, index, arm, target[:, 0] if task else None)
        loss = F.cross_entropy(logits, target[:, task] - task)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            mem.parameters(), 1.0, error_if_nonfinite=True
        )
        opt.step()
        trace.append([loss.item(), norm.item()])
        if (j + 1) % 16 == 0:
            print(arm, j + 1, flush=True)
    return np.array(trace)


@torch.no_grad()
def evaluate(net, mems, block, e):
    n = len(e["train"])
    lane = np.empty((len(e["tokens"]) - n, len(p.ARMS), 2), np.float32)
    amount = np.empty((*lane.shape[:-1], 8), np.float32)
    elapsed = []
    for j, arm in enumerate(p.ARMS):
        start = perf_counter()
        mem = mems[int(arm == "external")]
        for i in range(0, len(lane), 16):
            ix = torch.arange(
                n + i, n + min(i + 16, len(lane)), device=e["tokens"].device
            )
            choice = field(net, mem, block, e, ix, arm)
            quantity = field(net, mem, block, e, ix, arm, choice.argmax(1))
            lane[i : i + 16, j] = choice.cpu().numpy()
            amount[i : i + 16, j] = quantity.cpu().numpy()
        elapsed.append(perf_counter() - start)
        print("evaluated", arm, flush=True)
    restored = max(np.abs(v[:, 0] - v[:, -1]).max() for v in (lane, amount))
    return {
        "laneLogits": lane,
        "amountLogits": amount,
        "pred": np.stack([lane.argmax(-1), amount.argmax(-1) + 1], -1),
        "testSeconds": np.array(elapsed),
        "restoreError": np.array(restored),
    }


def collect(net, tok, view, device, memory_type, placement, *, seed):
    start = perf_counter()
    before = general(net, tok, view["general"], device)
    arrays = encode(tok, view)
    sim = similarities(net, tok, view, device)
    features, scale = evidence(view["keys"], sim, len(view["train"]))
    print("shared inputs", arrays["tokens"].shape, sim.shape, flush=True)
    entries = {
        **arrays,
        "features": features,
        **{k: view[k] for k in ("steps", "task", "train")},
    }
    e = {k: torch.as_tensor(v, device=device) for k, v in entries.items()}
    layers = net.model.language_model.layers
    block = layers[len(layers) // 3]
    state = {}
    mems = []
    hashes = []
    traces = []
    times = []
    prep = perf_counter() - start
    for arm in ("slot", "external"):
        torch.manual_seed(seed)
        mem = memory_type(net.lm_head.weight.shape[1])
        hashes.append(fingerprint(mem))
        mem.to(device)
        start = perf_counter()
        traces.append(fit(net, mem, block, e, arm))
        times.append(perf_counter() - start)
        mems.append(mem.eval())
        for name, w in mem.state_dict().items():
            state[arm + "_" + name] = w.detach().cpu().numpy().copy()
    np.testing.assert_array_equal(*hashes)
    result = evaluate(net, mems, block, e)
    diff = np.abs(before - general(net, tok, view["general"], device)).max(-1)
    return {
        **arrays,
        **state,
        **result,
        "sim": sim,
        "scale": scale,
        "keys": view["keys"],
        "initial": np.stack(hashes),
        "loss": np.stack(traces)[..., 0],
        "grad": np.stack(traces)[..., 1],
        "trainSeconds": np.array(times),
        "generalMax": diff,
        "generalError": np.array(diff.max()),
        "prepSeconds": np.array(prep),
        "steps": view["steps"],
        "task": view["task"],
        "layer": np.array(len(layers) // 3),
    }


if __name__ == "__main__":
    run(
        sys.argv[1],
        *(Path(s) for s in sys.argv[2:5]),
        *sys.argv[5:],
        source=p,
        base=8086,
        memory_type=Memory,
        collect=collect,
    )
