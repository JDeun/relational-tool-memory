"""R8728/29. One resident reader per child, with no torch import for text."""

import gc
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_repair_memodaybytes_data as data
from rtm_repair_memodaybytes_cache import Cache
from rtm_repair_memodaybytes_meter import measure
from rtm_repair_memodaybytes_sql import Front
from rtm_repair_memodayfresh_text import fit, predict
from rtm_repair_memodaysubject_swap import _exchange


def lexical(public, ep):
    model = fit(public["train"], public["trainSwap"], ep["y"])

    def build(lines):
        return {
            "role": np.asarray(
                predict(model, lines, [_exchange(v) for v in lines]), dtype=np.float64
            )
        }

    def choose(state, signs, dates):
        bit = np.where(state["role"] >= 0, signs[:, 0], signs[:, 1])
        return np.where(bit >= 0, dates[:, 0], dates[:, 1])

    return build, choose


def neural(tail, tok, ep, model, arm):
    import rtm_repair_memodaystatus_layer as layer
    import torch
    from rtm_repair_memodaybytes_pack import pack, unpack
    from rtm_repair_memodaycycle_run import bases, route
    from rtm_repair_memodayfresh_run import encode
    from torch.nn.functional import normalize

    def tensor(key):
        return torch.as_tensor(ep[model + "_" + key], device="cuda")

    if arm == "hidden":
        weight, center = tensor("weight"), tensor("center")
    else:
        w = tensor("w")
        if arm != "points":
            writer = tensor("writer")

    def build(lines):
        swapped = [_exchange(v) for v in lines]
        n = len(lines)
        a = encode(tail, tok, lines + swapped, "cuda")
        if arm == "hidden":
            x = torch.stack((a["h"], a["final"])).double() - center
            feat = torch.cat(normalize(x, dim=-1).unbind(0), dim=-1)
            role = normalize(feat[:n] - feat[n:], dim=-1) @ weight
            return {"role": role.cpu()}
        # Relation scores are computed on the original state before compression.
        out = {"basis": bases(tail, a, n, w)}
        if arm != "points":
            state = {k: a[k][:n] for k in ("h", "skip", "aux")}
            out.update(pack(state) if arm == "packed" else state)
        return out

    def choose(state, signs, dates):
        selected = route(state, signs, dates)
        if arm in ("points", "hidden"):
            return selected
        if arm == "packed":
            state.pop("basis")
            state = unpack(state, tail.width, tail.aux_width)
        sel = torch.as_tensor(selected, device="cuda")
        logits = layer.scope.write(tail, state, writer, sel, "internal")[0]
        return logits.argmax(1).cpu().numpy()

    return build, choose


def stream(front, public, limit, build, choose):
    bank = Cache(limit)
    ids = np.arange(256)
    ledger = {
        key: np.zeros(128, dtype=np.int64)
        for key in (
            "calls",
            "checks",
            "active",
            "commits",
            "hits",
            "misses",
            "evictions",
            "used",
            "peak",
        )
    }

    def call(i):
        phase, batch = divmod(i, 32)
        rows = ids[8 * batch : 8 * (batch + 1)]
        orders = public["orders"][phase, rows]
        before, checks = front.calls, front.rechecks
        if phase >= 2:
            ledger["commits"][i] = front.set_damage(rows, orders, phase == 2)
        lines, signs, dates = front.fetch(rows, orders)
        ledger["calls"][i] = front.calls - before
        ledger["checks"][i] = front.rechecks - checks
        ix = np.flatnonzero(signs[:, 0] != signs[:, 1])
        ledger["active"][i] = len(ix)
        days = np.where(signs[:, 0] > 0, dates[:, 0], dates[:, 1])
        if len(ix):
            state = bank.read(rows[ix], [lines[j] for j in ix], build)
            days[ix] = choose(state, signs[ix], dates[ix])
        for key in ("hits", "misses", "evictions", "used", "peak"):
            ledger[key][i] = getattr(bank, key)
        return days

    return call, ledger


def capacity(public, ep, reader, limit, device):
    with Front(public, ep) as front:
        warm, _ = stream(front, public, limit, *reader)
        for i in range(4):
            warm(i)
        del warm
        gc.collect()
        if device == "cuda":
            import torch

            torch.cuda.empty_cache()
        step, ledger = stream(front, public, limit, *reader)
        measured = measure(step, 128, device)
        if ledger["calls"].sum() != 4352 or ledger["commits"].sum() != 1152:
            raise AssertionError("Unexpected SQL budget")
        return {**measured, **ledger}


def worker(name, path, root, out, arm):
    start = perf_counter()
    public, ep = [
        data.io.load(root / data.file(n, label).name, data.PINS[n])
        for n, label in ((8726, "data"), (8727, "extra"))
    ]
    j = data.MODELS.index(name)
    if arm == "text":
        reader = lexical(public, ep)
        info = {"device": "cpu"}
    else:
        import rtm_failure_log_read as checkpoint
        import torch
        from rtm_repair_memodaycontext_run import make_tail
        from rtm_repair_memodaypair_run import REVISIONS

        torch.set_num_threads(4)
        torch.set_grad_enabled(False)
        torch.set_float32_matmul_precision("highest")
        net, tok, rev, mapped = checkpoint.reader(name, path, out)
        if (
            net.training
            or any(t.requires_grad for t in net.parameters())
            or rev != REVISIONS[j]
        ):
            raise ValueError("Unexpected checkpoint")
        net.to("cuda")
        versions = [t._version for t in net.parameters()]
        reader = neural(make_tail(net, tok), tok, ep, name, arm)
        torch.cuda.synchronize()
        info = {
            "device": "cuda",
            "revision": rev,
            "mapped": mapped,
            "torch": str(torch.__version__),
            "hardware": torch.cuda.get_device_name(),
        }

    ready = perf_counter() - start
    results = {}
    for k in [0, 1] if j == 0 else [1, 0]:
        results[k] = capacity(public, ep, reader, data.LIMITS[k], info["device"])
        print(name, arm, k, "completed", flush=True)
    if arm == "text":
        if "torch" in sys.modules:
            raise ValueError("Torch in CPU worker")
    elif versions != [t._version for t in net.parameters()]:
        raise ValueError("Changed checkpoint")
    arrays = {key: np.stack([results[k][key] for k in range(2)]) for key in results[0]}
    np.savez(out / "arm.npz", **arrays, setupS=np.asarray(ready))
    (out / "arm.json").write_text(json.dumps(info))


def run(name, path, root, out):
    n = 8728 + data.MODELS.index(name)
    dest = out / data.file(n, name).name
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    times = perf_counter()
    branches = []
    devices = []
    for arm in data.ARMS:
        with tempfile.TemporaryDirectory(dir=out) as temporary:
            worker_out = Path(temporary)
            # Preserve the inherited coordinator lock through the worker.
            subprocess.run(
                [sys.executable, __file__, name, str(path), str(root), temporary, arm],
                check=True,
                close_fds=False,
            )
            with np.load(worker_out / "arm.npz", allow_pickle=False) as ans:
                branches.append(dict(ans))
            devices.append(json.loads((worker_out / "arm.json").read_text()))
    raw = {key: np.stack([v[key] for v in branches]) for key in branches[0]}
    if not all(np.isfinite(v).all() for v in raw.values()):
        raise ValueError("Nonfinite measurements")
    data.io.save(
        dest,
        {
            "run": n,
            "registration": data.REG,
            "sources": [data.PINS[8726], data.PINS[8727]],
            "name": name,
            "seconds": perf_counter() - times,
            "arms": data.ARMS,
            "limits": data.LIMITS,
            "workers": devices,
            "layout": "One worker per method. Each runs two byte limits. Cumulative cache counters, per-batch SQL reads and updated rows. Missing energy is -1.",
        },
        raw,
    )


if __name__ == "__main__":
    args = (sys.argv[1], *(Path(s) for s in sys.argv[2:5]))
    if len(sys.argv) == 5:
        run(*args)
    elif len(sys.argv) == 6 and sys.argv[5] in data.ARMS:
        worker(*args, sys.argv[5])
    else:
        raise ValueError("Unexpected worker arguments")
