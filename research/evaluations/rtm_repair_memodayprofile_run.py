"""R8548/49. Sequential, paired inference measurements on one locked GPU."""

import sys
from pathlib import Path

import numpy as np
import rtm_failure_log_read as checkpoint
import rtm_repair_memodaycontext_layer as layer
import rtm_repair_memodaykeys_layer as kv
import rtm_repair_memodayprofile_data as data
import rtm_repair_memomatrix_live as live
import torch
from rtm_repair_memodaycontext_run import make_tail
from rtm_repair_memodaykeys_attention import KeyTail
from rtm_repair_memodaypair_run import REVISIONS, clock
from rtm_repair_memodayprofile_clock import measure
from rtm_repair_memodayprofile_front import Front


def prepare(public, front, tok, batch):
    p, o = (public[k + str(batch)] for k in ("p", "o"))
    if batch == 8:
        marked, other, _ = front.fetch(p, o)

        def sizes(texts):
            return [len(tok(s, add_special_tokens=True).input_ids) for s in texts]

        order = np.lexsort((sizes(other), sizes(marked)))
        p, o = p[order], o[order]
    return p.reshape(-1, batch), o.reshape(-1, batch)


def encode(tail, tok, front, p, o, device):
    marked, other, days = front.fetch(p, o)
    lines = [list(tok(s, add_special_tokens=True).input_ids) for s in marked + other]
    rec = {}
    for rows, tokens in live._batches(lines, device):
        for key, values in tail.collect(tokens).items():
            if key not in rec:
                rec[key] = values.new_empty((len(lines), values.size(1)))
            rec[key].index_copy_(0, rows, values)
    return rec, torch.as_tensor(days, device=device)


def restore(net, src, prefix, device):
    state = {
        k: torch.from_numpy(src[prefix + k.replace(".", "_")]) for k in net.state_dict()
    }
    net.load_state_dict(state)
    return net.eval().requires_grad_(False).to(device)


class Readers:
    def __init__(self, tail, name, weights, device):
        self.tail = tail
        src = {
            k.removeprefix(name + "_"): v
            for k, v in weights.items()
            if k.startswith(name + "_")
        }
        self.center = torch.as_tensor(src["center"], device=device)
        self.eye = torch.eye(8, device=device)
        self.binary = None
        if name == "qwen":
            self.binary = restore(
                layer.Binding(tail.width, True), src, "s0_binary_", device
            )
        else:
            self.mu, self.w = [
                torch.as_tensor(src[k], device=device) for k in ("mu", "ridge")
            ]
        self.scalar = restore(layer.Binding(tail.width), src, "s0_internal_", device)
        self.memory = [
            restore(kv.Memory(tail), src, f"k0_{path}_", device)
            for path in ("internal", "direct")
        ]
        self.bytes = np.array(
            [
                sum(v.nbytes for k, v in src.items() if k.startswith(prefix))
                for prefix in (
                    "s0_binary_" if self.binary else ("mu", "ridge"),
                    "s0_internal_",
                    "k0_internal_",
                    "k0_direct_",
                )
            ]
        )
        self.centers = np.array(
            [0 if self.binary is None else self.center.nbytes]
            + [self.center.nbytes] * 3
        )

    def decide(self, arm, features):
        rec, pair = features
        n = len(pair)
        if arm == 0 and self.binary is None:
            z = (rec["final"][:n] - rec["final"][n:]).double() - self.mu
            score = z @ self.w
            return torch.where(score >= 0, pair[:, 0], pair[:, 1])
        z = rec["h"][:n] - rec["h"][n:] - self.center
        x = z / layer.rms(z)
        if arm == 0:
            return torch.where(self.binary.score(x) >= 0, pair[:, 0], pair[:, 1])
        sub = {k: v[:n] for k, v in rec.items()}
        if arm == 1:
            logits = layer.response(
                self.scalar,
                self.tail,
                sub,
                self.scalar.score(x),
                self.eye[pair],
                "internal",
            )[0]
        else:
            net = self.memory[arm - 2]
            path = "internal" if arm == 2 else "direct"
            logits = kv.response(self.tail, sub, net.keys(x), net.values(pair), path)[0]
        return logits.argmax(-1)


def profile(encode_row, readers, front, plan, cached, device):
    cache = [encode_row(i) for i in range(len(plan))] if cached else []
    size = sum(pair.nbytes + sum(v.nbytes for v in rec.values()) for rec, pair in cache)

    def entry(arm):
        def run(i):
            features = cache[i] if cached else encode_row(i)
            return readers.decide(arm, features).cpu().numpy()

        return run

    before = front.calls
    wall, pred = measure([entry(a) for a in range(4)], plan, device=device, warmups=4)
    return wall, pred, np.array(front.calls - before), np.array(size)


@torch.no_grad()
def capture(tail, tok, public, weights, name, device):
    out = {}
    with Front(public, public) as front:
        for b in ("1", "8"):
            out["p" + b], out["o" + b] = prepare(public, front, tok, int(b))
        encode(tail, tok, front, out["p1"][0], out["o1"][0], device)
        readers = Readers(tail, name, weights, device)
        out.update(weightBytes=readers.bytes, centerBytes=readers.centers)
        for setting in data.SETTINGS:
            b = setting[-1]

            def encode_row(i, b=b):
                return encode(
                    tail, tok, front, out["p" + b][i], out["o" + b][i], device
                )

            result = profile(
                encode_row,
                readers,
                front,
                public[setting],
                setting.startswith("cached"),
                device,
            )
            for suffix, v in zip(
                ("", "Pred", "Calls", "CacheBytes"), result, strict=True
            ):
                out[setting + suffix] = v
            print(name, setting, "complete", flush=True)
    return out


def run(name, path, root, out, device="cuda"):
    start = clock(device)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    j = data.MODELS.index(name)
    n = 8548 + j
    dest = out / data.file(n, name).name
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    public, episodes = [
        data.io.load(root / data.file(i, label).name, data.PINS[i])
        for i, label in ((8546, "data"), (8547, "extra"))
    ]
    net, tok, rev, mapped = checkpoint.reader(name, path, out)
    if (
        net.training
        or any(t.requires_grad for t in net.parameters())
        or rev != REVISIONS[j]
    ):
        raise ValueError("Unexpected checkpoint")
    net.to(device)
    tail = KeyTail(net, make_tail(net, tok).ids.tolist())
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
            "sources": [data.PINS[8546], data.PINS[8547]],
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
            "settings": data.SETTINGS,
            "warmups": 4,
            "layout": "Each row uses identical inputs for all four readers. Timing columns wall ms per batch, CPU process ms, incremental and total CUDA peak allocated bytes. SQL count includes warmups. Resident shared reader weights. Cached feature extraction is outside the timer.",
        },
        raw,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(s) for s in sys.argv[2:5]), *sys.argv[5:])
