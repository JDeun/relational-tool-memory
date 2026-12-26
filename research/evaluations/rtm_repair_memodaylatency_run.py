"""R8579/80. Time direct selection and three progressively shorter RTM paths."""

import sys
from pathlib import Path

import numpy as np
import rtm_failure_log_read as checkpoint
import rtm_repair_memodaylatency_data as data
import rtm_repair_memodayrank_layer as rank
import rtm_repair_memodayscope_layer as layer
import torch
from rtm_repair_memodaycontext_run import make_tail
from rtm_repair_memodaypair_run import REVISIONS, clock
from rtm_repair_memodayprofile_front import Front
from rtm_repair_memodayprofile_run import encode, prepare, profile
from rtm_repair_memodayscope_data import cue


class RuleFront(Front):
    def fetch(self, pids, oids):
        marked, opposite, pairs = super().fetch(pids, oids)
        return [cue(x) for x in marked], [cue(x) for x in opposite], pairs


class Readers:
    """Reproduce R8574 arms 10, 0, 14 and 20 from first-seed weights."""

    def __init__(self, tail, name, weights, device):
        self.tail = tail
        width = tail.width
        sign = weights[name + "_orientation"]
        if sign.shape != () or sign.item() not in (-1, 1):
            raise ValueError("Expected a frozen training orientation")
        self.orientation = int(sign)

        def load(key, shape):
            x = weights[name + "_" + key]
            if x.shape != shape or x.dtype != np.float32 or not np.isfinite(x).all():
                raise ValueError(f"Invalid frozen weights for {key}")
            return torch.as_tensor(x, device=device)

        self.linear = load("linear", (width,))
        self.center = load("center", (width,))
        self.rank = load("rank", (2, width))
        self.internal = load("internal", (8, width))
        # Per-path requirements. The sign path uses only the first rank vector.
        self.bytes = np.array(
            [
                self.linear.nbytes,
                self.rank.nbytes + self.internal.nbytes,
                self.rank.nbytes,
                self.rank[0].nbytes + sign.nbytes,
            ]
        )
        self.centers = np.array([self.center.nbytes, 0, 0, 0])

    def decide(self, arm, features):
        rec, pairs = features
        n = len(pairs)
        if arm == 0:
            final = rec["final"]
            x = layer.normalized(final[:n].float() - final[n:].float(), self.center)
            return layer.lookup(layer.linear(x, self.linear), pairs)
        if arm == 3:
            h = rec["h"]
            gate = rank.proxy({"h": h[:n]}, {"h": h[n:]}, self.rank)
            return layer.lookup(self.orientation * gate, pairs)
        if arm not in (1, 2):
            raise ValueError("Unknown day reader")
        left = {k: v[:n] for k, v in rec.items()}
        right = {k: v[n:] for k, v in rec.items()}
        score = rank.steer(self.tail, left, right, self.rank)[0]
        day = layer.lookup(score, pairs)
        if arm == 2:
            return day
        logits, _ = layer.write(self.tail, left, self.internal, day, "internal")
        return logits.argmax(-1)


@torch.no_grad()
def capture(tail, tok, public, weights, name, device):
    out = {}
    with RuleFront(public, public) as front:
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
    n = 8579 + j
    dest = out / data.file(n, name).name
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    public, episodes = [
        data.io.load(root / data.file(i, label).name, data.PINS[i])
        for i, label in ((8577, "data"), (8578, "extra"))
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
            "sources": [data.PINS[8577], data.PINS[8578]],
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
            "layout": "Each row uses identical inputs for all four readers. Timing columns wall ms per batch, CPU process ms, incremental and total CUDA peak allocated bytes. SQL count includes warmups. Resident shared reader weights. Required bytes for the proxy include one gate vector and its saved orientation. Cached feature extraction is outside the timer.",
        },
        raw,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(s) for s in sys.argv[2:5]), *sys.argv[5:])
