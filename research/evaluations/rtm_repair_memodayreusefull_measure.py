"""R9307. Re-evaluate or retain complete GPU states under evidence and pairing changes."""

import sys
from pathlib import Path
from time import perf_counter_ns, process_time_ns

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodayfocuscost_measure as base
import rtm_repair_memodayfocusgpu_measure as gpu
from rtm_prefix_locks import PINS

REG = "0978a4d811e9d056d3e4dd67ad5334c6c2cbe119"
focus = base.focus
NAMES = ("measure", "score", "verify")
ARMS = ("shared", "off", "direct", "post")
EVIDENCE = (0, 0, 1, 2, 0, 1, 2, 0)
TOPOLOGY = (0, 0, 0, 0, 1, 1, 1, 0)


def file(n, label):
    if n not in range(9307, 9310) or label != NAMES[n - 9307]:
        raise ValueError("Unknown state cache stage")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayreusefull-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 9307]), PINS[n])


def panels(index):
    swap = np.random.default_rng(930701).permutation(16)[:4]
    out = np.stack([index, index]).astype(np.int64)
    sub = out[1].reshape(16, 4, 4, 2)
    sub[swap] = np.array([1, 0, 2, 3])[sub[swap]]
    return out


def dirty(previous, index):
    if previous is None:
        return np.arange(16)
    return np.flatnonzero((previous != index).reshape(16, -1).any(1))


def build_reader(block, inputs, coefficients):
    import torch

    norm, mlp = block.post_attention_layernorm, block.mlp
    lang = torch.arange(64, device=inputs.device) % 2

    def build(arm, slots, indices):
        x = inputs.index_select(0, slots)
        if arm in (2, 3):
            value = x if arm == 2 else x + mlp(norm(x))
            value = value[None]
        else:
            ids = indices.index_select(0, slots).permute(2, 0, 1)
            pair = x[torch.arange(len(x), device=x.device)[:, None], ids]
            mean = pair.mean(0)
            if arm == 1:
                value = (mean + mlp(norm(mean)))[None]
            else:
                gate = mlp.act_fn(mlp.gate_proj(norm(mean)))
                up = mlp.up_proj(norm(x))[
                    torch.arange(len(x), device=x.device)[:, None], ids
                ]
                delta = mlp.down_proj((gate * up).contiguous().view(-1, gate.shape[-1]))
                value = pair + delta.view_as(pair)
        a, b = coefficients[arm]
        l = lang[slots]
        y = (value * a[l][None, :, None]).sum(-1) + b[l][None, :, None]
        return value, y

    return build


def trajectory(build, bank, indices, kind):
    """Only the previous report keys and payload persist across requests."""
    import torch
    from rtm_repair_memodaygate_layer import GateMemory

    mem = GateMemory()
    cache = None
    prev = None
    arm = kind % 4
    all_slots = torch.arange(64, device="cuda")
    row = all_slots[:, None]

    def step(left, right, requests):
        nonlocal cache, prev
        index, device_index = requests
        mem.update(left, right)
        select = (mem.relation < 0).long().cuda()
        if cache is None:
            current = build(arm, all_slots, device_index)
            rebuilt = 16
        else:
            current = cache
            rebuilt = 0
            if arm < 2:
                changes = dirty(prev, index)
                rebuilt = len(changes)
                if rebuilt:
                    slots = torch.as_tensor(
                        (changes[:, None] * 4 + np.arange(4)).ravel(), device="cuda"
                    )
                    patch = build(arm, slots, device_index)
                    for dest, source in zip(current, patch, strict=True):
                        dest.index_copy_(1, slots, source)
        if kind >= 4:
            cache = current
            if arm < 2:
                prev = index.copy()
        state, score = current
        if arm < 2:
            take = select if arm == 0 else torch.zeros_like(select)
            h, y = state[take, all_slots], score[take, all_slots]
        else:
            take = torch.where(
                select[..., None].bool(), device_index[..., 1], device_index[..., 0]
            )
            h, y = state[0, row, take], score[0, row, take]
        return h, y, y > 0, rebuilt

    def run(t):
        return step(bank[0], bank[1][EVIDENCE[t]], indices[TOPOLOGY[t]])

    def storage():
        return (
            sum(v.numel() * v.element_size() for v in cache)
            if cache is not None
            else 0,
            prev.nbytes if prev is not None else 0,
            mem.relation.numpy(),
        )

    return run, storage


def measure(block):
    import torch

    bank = focus.read(9267)
    heads = focus.read(9269)
    panel = focus.read(9270)
    coeff = []
    for key in ("shared", "shared", "direct", "post"):
        loc, sd, w, b = [
            heads[key + "_" + suffix] for suffix in ("loc", "sd", "w", "bias")
        ]
        a = w / sd
        coeff.append(
            tuple(
                torch.as_tensor(v, dtype=torch.float32, device="cuda")
                for v in (a, b - (loc * a).sum(-1))
            )
        )
    x = base.pack(panel["x"], bank["index"])[0]
    build = build_reader(
        block.cuda(), torch.from_numpy(x).reshape(64, 4, 1024).cuda(), coeff
    )
    index = panels(bank["index"])
    requests = [(v, torch.from_numpy(v).cuda()) for v in index]
    history = tuple(torch.from_numpy(bank[k]) for k in ("left", "right"))
    rng = np.random.default_rng(930702)
    shape = (24, 8, 8)
    raw = {
        k: np.empty(shape, np.int64)
        for k in ("wall", "cpu", "retained", "metadata", "peak", "rebuild")
    }
    raw.update(
        index=index,
        order=np.stack([rng.permutation(8) for _ in range(24)]),
        scores=np.empty((*shape, 2, 64, 4), np.float32),
        pred=np.empty((*shape, 2, 64, 4), bool),
        newState=np.empty((4, 2, 64, 4, 1024), np.float32),
        direction=np.empty((8, 2, 64), np.int8),
        stateError=np.empty((8, 8)),
    )
    gpu.exclusive()
    for _ in range(3):
        for arm in range(8):
            run, _storage = trajectory(build, history, requests, arm)
            for t in range(8):
                run(t)
            del run, _storage
    for j, order in enumerate(raw["order"]):
        for arm in order.tolist():
            run, storage = trajectory(build, history, requests, arm)
            for t in range(8):
                k = j, arm, t
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                origin = torch.cuda.memory_allocated()
                w, c = perf_counter_ns(), process_time_ns()
                h, y, p, recompute = run(t)
                torch.cuda.synchronize()
                raw["cpu"][k] = process_time_ns() - c
                raw["wall"][k] = perf_counter_ns() - w
                raw["peak"][k] = torch.cuda.max_memory_allocated() - origin
                raw["scores"][k] = y.cpu().numpy()
                raw["pred"][k] = p.cpu().numpy()
                raw["rebuild"][k] = recompute
                raw["retained"][k], raw["metadata"][k], direction = storage()
                if j == 0 and arm == order[0]:
                    raw["direction"][t] = direction
                elif not np.array_equal(raw["direction"][t], direction):
                    raise ValueError("Unequal relation evidence")
                del h, y, p
            del run, storage
    gpu.exclusive()
    for arm, key in enumerate(("h", "off", "x", "z")):
        full, _one = trajectory(build, history, requests, arm)
        cached, _two = trajectory(build, history, requests, arm + 4)
        for t in range(8):
            target = full(t)[0].cpu().numpy()
            restored = cached(t)[0].cpu().numpy()
            error = 0.0
            if t == 4:
                raw["newState"][arm] = target
            if not TOPOLOGY[t]:
                chosen = raw["direction"][t, ..., None, None] > 0
                ref = panel[key] if arm == 1 else np.where(chosen, *panel[key])
                error = float(np.abs(target - ref).max())
            raw["stateError"][arm, t] = error
            raw["stateError"][arm + 4, t] = max(
                error, float(np.abs(target - restored).max())
            )
    gpu.exclusive()
    return raw


def main(path, dest):
    import copy

    import qwen35_checkpoint as q
    import torch

    out = dest / file(9307, "measure").name
    if out.exists() or out.with_suffix(".npz").exists():
        raise FileExistsError(out)
    gpu.exclusive()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    if torch.cuda.device_count() != 1 or torch.backends.cuda.matmul.allow_tf32:
        raise ValueError("Expected one GPU with TF32 disabled")
    net, _ = q.load_checkpoint(path)
    original = net.model.language_model.layers[16]
    block = copy.deepcopy(original)
    with torch.no_grad():
        raw = measure(block)
    for a, b in zip(original.parameters(), block.parameters(), strict=True):
        if not torch.equal(a, b.cpu()):
            raise ValueError("Unexpected weight update")
    io.save(
        out,
        {
            "run": 9307,
            "registration": REG,
            "sources": [PINS[k] for k in (9267, 9269, 9270)],
            "revision": q.REVISION,
            "torch": str(torch.__version__),
            "cuda": torch.version.cuda,
            "device": torch.cuda.get_device_name(),
            "arms": ARMS,
            "seeds": [930701, 930702],
            "layout": "24 rounds, four recompute then four reuse arms, eight stages. Joined on CPU, FP32 GPU full states and scores. Time ns, incremental CUDA peaks and retained payloads in bytes. Diagnostics outside measurement.",
        },
        raw,
    )


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
