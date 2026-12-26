"""R8697/8. Time cold fills, shared hits and receipt corrections in one run."""

import sys
from pathlib import Path

import numpy as np
import rtm_failure_log_read as checkpoint
import rtm_repair_memodaycycle_data as data
import rtm_repair_memodaystatus_layer as layer
import torch
from rtm_repair_memodaycontext_run import make_tail
from rtm_repair_memodaycycle_cache import Cache
from rtm_repair_memodayfresh_front import Front
from rtm_repair_memodayfresh_run import encode
from rtm_repair_memodayfresh_text import fit, predict
from rtm_repair_memodaypair_run import REVISIONS, clock
from rtm_repair_memodayprofile_clock import measure
from rtm_repair_memodaysubject_swap import _exchange
from torch.nn.functional import normalize


def bases(tail, rec, n, w):
    # Only ++ and +- are needed since exchanging opposite edits reverses z.
    left = layer.pick(rec, slice(0, n))
    right = layer.pick(rec, slice(n, 2 * n))
    scores = []
    for sign in (1, -1):
        flags = w.new_tensor([[1, sign]]).expand(n, 2)
        a = layer.intervene(tail, left, w, flags)[0]
        b = layer.intervene(tail, right, w, flags.flip(-1))[0]
        scores.append((a + b) / 2)
    return torch.stack(scores, dim=1).cpu()


def route(state, signs, dates):
    if "basis" in state:
        basis = state["basis"].numpy()
        z = signs[:, 0] * np.where(signs[:, 0] == signs[:, 1], basis[:, 0], basis[:, 1])
    else:
        z = np.where(state["role"].numpy() >= 0, signs[:, 0], signs[:, 1])
    return np.where(z >= 0, dates[:, 0], dates[:, 1])


@torch.no_grad()
def capture(tail, tok, public, episodes, name, device):
    def tensor(key):
        return torch.as_tensor(episodes[name + "_" + key], device=device)

    weight, center, w, writer = map(tensor, ("weight", "center", "w", "writer"))
    text = fit(public["train"], public["trainSwap"], episodes["y"])

    def build(k, lines):
        swapped = [_exchange(v) for v in lines]
        n = len(lines)
        if k == 3:
            return {"role": torch.from_numpy(predict(text, lines, swapped))}
        a = encode(tail, tok, lines + swapped, device)
        if k == 2:
            x = torch.stack((a["h"], a["final"])).double() - center
            feat = torch.cat(normalize(x, dim=-1).unbind(0), dim=-1)
            role = normalize(feat[:n] - feat[n:], dim=-1) @ weight
            return {"role": role.cpu()}
        out = {"basis": bases(tail, a, n, w)}
        if k == 0:
            out.update({key: a[key][:n] for key in ("h", "skip", "aux")})
        return out

    calls = np.zeros((128, 4), dtype=np.int64)
    misses = np.zeros_like(calls)
    corrupt = {**episodes, "histDay": episodes["damaged"]}
    plan = public["plan"]
    with Front(public, episodes) as normal, Front(public, corrupt) as bad:

        def entry(k, bank):
            def run(i):
                phase, batch = divmod(i, 16)
                section = (phase, slice(8 * batch, 8 * (batch + 1)))
                service = bad if phase % 4 == 2 else normal
                before = service.calls
                lines, signs, dates = service.fetch(
                    public["notice"][section], public["orders"][section]
                )
                calls[i, k] = service.calls - before
                old = bank.misses
                state = bank.read(public["slot"][section], lines, lambda x: build(k, x))
                misses[i, k] = bank.misses - old
                day = route(state, signs, dates)
                if k != 0:
                    return day
                selected = torch.as_tensor(day, device=device)
                logits = layer.scope.write(tail, state, writer, selected, "internal")[0]
                return logits.argmax(1).cpu().numpy()

            return run

        warm = [entry(k, Cache()) for k in range(4)]
        for i, row in enumerate(plan[:4]):
            for arm in row:
                warm[arm](i)
        del warm
        start = normal.calls + bad.calls
        if start != 4 * 4 * 8 * 3:
            raise AssertionError("Incorrect warmup budget")
        calls.fill(0)
        misses.fill(0)
        banks = [Cache() for _ in range(4)]
        methods = [entry(k, bank) for k, bank in enumerate(banks)]
        time, pred = measure(methods, plan, device, warmups=0)
        if normal.calls + bad.calls - start != calls.sum():
            raise AssertionError("Lost SQL reads")
    return {
        "time": time,
        "timedPred": pred,
        "calls": calls,
        "misses": misses,
        "payload": np.array([b.payload for b in banks], dtype=np.int64),
        "plan": plan,
        "warmupCalls": np.asarray(start),
    }


def run(name, path, root, out, device="cuda"):
    start = clock(device)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    j = data.MODELS.index(name)
    n = 8697 + j
    dest = out / data.file(n, name).name
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    public, episodes = [
        data.io.load(root / data.file(i, label).name, data.PINS[i])
        for i, label in ((8695, "data"), (8696, "extra"))
    ]
    net, tok, rev, mapped = checkpoint.reader(name, path, out)
    if (
        net.training
        or any(t.requires_grad for t in net.parameters())
        or rev != REVISIONS[j]
    ):
        raise ValueError("Unexpected checkpoint")
    net.to(device)
    tail = make_tail(net, tok)
    versions = [t._version for t in net.parameters()]
    raw = capture(tail, tok, public, episodes, name, device)
    if versions != [t._version for t in net.parameters()] or not all(
        np.isfinite(x).all() for x in raw.values()
    ):
        raise ValueError("Changed parameters or nonfinite trace")
    data.io.save(
        dest,
        {
            "run": n,
            "registration": data.REG,
            "sources": [data.PINS[8695], data.PINS[8696]],
            "name": name,
            "revision": rev,
            "mapped": mapped,
            "device": device,
            "hardware": torch.cuda.get_device_name() if device == "cuda" else "CPU",
            "torch": str(torch.__version__),
            "seconds": clock(device) - start,
            "ids": tail.ids.tolist(),
            "seed": 851811,
            "arms": data.ARMS,
            "schedule": 869501,
            "warmups": 4,
            "columns": data.COLUMNS,
            "layout": "4 disjoint caches with 128 slots. Wall/process ms, additional/total CUDA bytes, per-batch reads and misses exclude 4 sacrificial warmups. Payload measures retained tensor bytes excluding key and object overhead.",
        },
        raw,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(s) for s in sys.argv[2:5]), *sys.argv[5:])
