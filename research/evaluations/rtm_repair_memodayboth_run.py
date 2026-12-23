"""R8643/44. Capture common and odd effects and their actual interventions."""

import sys
from pathlib import Path

import numpy as np
import rtm_failure_log_read as checkpoint
import rtm_repair_memodayboth_data as data
import rtm_repair_memodayboth_layer as layer
import rtm_repair_memodayrank_layer as rank
import rtm_repair_memodayscope_layer as scope
import rtm_repair_memomatrix_live as live
import torch
from rtm_repair_memodayboth_clock import benchmark
from rtm_repair_memodaycontext_run import asarray, make_tail, validate
from rtm_repair_memodaypair_run import REVISIONS, clock


@torch.no_grad()
def capture(tail, tok, public, ep, name, device):
    def get(key):
        return torch.as_tensor(ep[name + "_" + key], device=device)

    tr, _ = live.collect(tail, tok, public["train"], device)
    train = layer.states(tr)
    head = layer.fit(train, torch.as_tensor(ep["label"], device=device))
    a, lines = live.collect(tail, tok, public["marked"], device)
    b, opposite = live.collect(tail, tok, public["other"], device)
    general, _ = live.collect(tail, tok, public["general"], device)
    u, v = layer.scores(head, a, b)
    single = layer.project(head, layer.states(a), 2)
    out = {
        k: asarray(x)
        for k, x in {
            **head,
            "train": train,
            "left": layer.states(a),
            "right": layer.states(b),
            "u": u,
            "v": v,
            "single": single,
            "off": a["logits"],
        }.items()
    }
    test, wrong, restored = [
        torch.as_tensor(ep[k], device=device) for k in ("test", "wrong", "restored")
    ]
    pos = torch.arange(120, device=device)
    p, o = pos * 512 // 120, pos % 32
    rows = []
    for j, seed in enumerate(data.SEEDS):
        ranked = get("learned")[j, 0]
        orientation = get("orientation")[j]
        writer = get("internal_v")[j]
        direction = ranked[1] * orientation
        old = rank.steer(tail, a, b, ranked)[0]
        margin, logits, delta = layer.intervene(tail, a, b, direction, (u + v)[:, 0])
        difference = layer.intervene(tail, a, b, direction, v[:, 0])[0]
        shared = layer.intervene(tail, a, b, direction, u[:, 0])[0]
        values = scope.all_days(tail, a, writer, "internal")
        chosen = scope.lookup(margin[p], test[o])
        edit = scope.rms(a["h"][p]) * writer[chosen]
        observed = []
        for texts, change, expected in (
            (lines, delta[0, p], logits[0, p]),
            (opposite, delta[1, p], logits[1, p]),
            (lines, edit, values[p, chosen]),
        ):
            native, _ = validate(tail, texts, p, change, expected, False)
            observed.append(asarray(native))
        receipt = torch.stack(
            [
                scope.replace(tail, a, {"internal": writer}, margin, entry)
                for entry in (wrong, restored)
            ]
        )
        result = {
            k: asarray(x)
            for k, x in {
                "margin": margin,
                "logits": logits,
                "delta": delta,
                "prior": old,
                "difference": difference,
                "shared": shared,
                "values": values,
                "receipt": receipt,
            }.items()
        }
        result.update(
            live=np.stack(observed),
            general=live.general(tail, tok, public["general"], device, general, edit),
        )
        print("checked", seed, flush=True)
        if j == 0:
            out.update(
                benchmark(
                    tail, tok, public, ep, head, ranked, writer, direction, device
                )
            )
            print("meter complete", flush=True)
        rows.append(result)
    out.update({k: np.stack([x[k] for x in rows]) for k in rows[0]})
    return out


def run(name, path, root, out, device="cuda"):
    start = clock(device)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    j = data.MODELS.index(name)
    n = 8643 + j
    dest = out / data.file(n, name).name
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    public, episodes = [
        data.io.load(root / data.file(i, label).name, data.PINS[i])
        for i, label in ((8641, "data"), (8642, "extra"))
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
            "sources": [data.PINS[8641], data.PINS[8642]],
            "name": name,
            "revision": rev,
            "mapped": mapped,
            "device": device,
            "hardware": torch.cuda.get_device_name() if device == "cuda" else "CPU",
            "torch": str(torch.__version__),
            "seconds": clock(device) - start,
            "ids": tail.ids.tolist(),
            "seeds": data.SEEDS,
            "fitted": ("shared", "difference", "single"),
            "targets": ["mean", "halfDifference", "self"],
            "steps": 0,
            "batch": 8,
            "timed": data.ARMS[:4],
            "arms": data.ARMS,
            "versions": ["clean", "wrong", "restored"],
            "warmups": 4,
            "layout": "Float64 ridge at 1 and 0.01 on 256 training strings. Shuffled 512 unseen requests. Timings on first seed and first 256 only. Wrong and restored evidence runs outside timing.",
        },
        raw,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(s) for s in sys.argv[2:5]), *sys.argv[5:])
