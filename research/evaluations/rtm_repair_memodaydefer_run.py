"""R8721/2. Run only needed branches; test isolated cache continuation separately."""

import sys
from pathlib import Path

import numpy as np
import rtm_failure_log_read as checkpoint
import rtm_repair_memodaydefer_data as data
import rtm_repair_memodaystatus_layer as layer
import torch
from rtm_repair_memodaycontext_run import make_tail
from rtm_repair_memodaycycle_cache import Cache
from rtm_repair_memodaycycle_run import bases, route
from rtm_repair_memodaydefer_continuation import probe
from rtm_repair_memodaydefer_front import Front
from rtm_repair_memodayfresh_run import encode
from rtm_repair_memodayfresh_text import fit, predict
from rtm_repair_memodaypair_run import REVISIONS, clock
from rtm_repair_memodayprofile_clock import measure
from rtm_repair_memodaysubject_swap import _exchange
from torch.nn.functional import normalize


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
        if k < 2:
            out.update({key: a[key][:n] for key in ("h", "skip", "aux")})
        return out

    plan = public["plan"]
    ids = np.arange(256)
    counts = {
        k: np.zeros((128, 4), dtype=np.int64)
        for k in ("calls", "checks", "active", "misses")
    }
    with Front(public, episodes) as front:

        def entry(k, banks):
            def run(i):
                phase, batch = divmod(i, 32)
                rows = slice(8 * batch, 8 * (batch + 1))
                before, checked = front.calls, front.rechecks
                lines, signs, dates = front.fetch(
                    ids[rows], public["orders"][phase, rows], damaged=phase == 2
                )
                counts["calls"][i, k] = front.calls - before
                counts["checks"][i, k] = front.rechecks - checked
                ix = (
                    np.arange(8)
                    if k == 1
                    else np.flatnonzero(signs[:, 0] != signs[:, 1])
                )
                counts["active"][i, k] = len(ix)
                days = np.where(signs[:, 0] > 0, dates[:, 0], dates[:, 1])
                if len(ix):
                    bank = banks[batch // 16]
                    prior = bank.misses
                    state = bank.read(
                        ids[rows][ix] % 128,
                        [lines[j] for j in ix],
                        lambda x: build(k, x),
                    )
                    counts["misses"][i, k] = bank.misses - prior
                    chosen = route(state, signs[ix], dates[ix])
                    if k < 2:
                        sel = torch.as_tensor(chosen, device=device)
                        chosen = (
                            layer.scope.write(tail, state, writer, sel, "internal")[0]
                            .argmax(1)
                            .cpu()
                            .numpy()
                        )
                    days[ix] = chosen
                return days

            return run

        warm = [entry(k, [Cache(), Cache()]) for k in range(4)]
        for i, row in enumerate(plan[:4]):
            for arm in row:
                warm[arm](i)
        del warm
        start = front.calls
        for v in counts.values():
            v.fill(0)
        banks = [[Cache(), Cache()] for _ in range(4)]
        time, pred = measure(
            [entry(k, v) for k, v in enumerate(banks)], plan, device, warmups=0
        )
        if start != 544 or (front.calls - start) != counts["calls"].sum():
            raise AssertionError("Unaccounted database access")
    payload = np.asarray([sum(b.payload for b in group) for group in banks])
    print("profiled", flush=True)
    diagnostics = probe(tail, tok, name, public, episodes, device)
    print("validated followups", flush=True)
    return {
        **counts,
        **diagnostics,
        "time": time,
        "timedPred": pred,
        "plan": plan,
        "payload": payload,
    }


def run(name, path, root, out, device="cuda"):
    start = clock(device)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    j = data.MODELS.index(name)
    n = 8721 + j
    dest = out / data.file(n, name).name
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    public, episodes = [
        data.io.load(root / data.file(i, label).name, data.PINS[i])
        for i, label in ((8719, "data"), (8720, "extra"))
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
            "sources": [data.PINS[8719], data.PINS[8720]],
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
            "schedule": 871901,
            "warmups": 4,
            "columns": data.COLUMNS,
            "layout": "Deferred read, eager write, conditional hidden and text. Four passes x 32 batches. Untimed matched cache probes on 64 notices. Off, A, B, reapply A, reapply B.",
        },
        raw,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(s) for s in sys.argv[2:5]), *sys.argv[5:])
