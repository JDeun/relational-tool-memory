"""R8363–64. Complete the four conditional branches on the same frozen models."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_repair_memostillprobe_data as d
import torch
from rtm_repair_memosplit_run import fingerprint
from rtm_repair_memostill_layer import Reader
from rtm_repair_memostill_run import encode
from rtm_repair_memotwin_layer import Writer, execute

ARMS = ("common", "fourth0", "fourth1")


@torch.no_grad()
def collect(net, tok, v, prior, catalog, old, device):
    eq = np.testing.assert_array_equal
    block = net.model.language_model.layers[int(prior["layer"])]
    writer = Writer(net.lm_head.weight.shape[-1])
    writer.load_state_dict(
        {k: torch.from_numpy(prior["slot_" + k]) for k in writer.state_dict()}
    )
    writer = writer.eval().requires_grad_(False).to(device)
    eq(fingerprint(writer), old["fingerprint"])

    def tensor(x):
        return torch.as_tensor(x, device=device)

    bits = v["bits"][128:]
    tokens, bounds, digits = encode(
        tok, bits, v["conditions"][128:], v["language"][128:]
    )
    eq(tokens, old["testTokens"])
    eq(bounds, old["testBounds"])
    eq(digits, prior["ids"])
    t, b, ids = map(tensor, (tokens, bounds, digits))
    reader = Reader(
        tensor(old["trainPrefix"]), tensor(prior["trainLabel"]), v["conditions"]
    ).eval()
    score = reader(tensor(old["testPrefix"]), reader.cross)
    np.testing.assert_allclose(score.cpu().numpy(), old["scores"], atol=1e-9, rtol=0)
    known = reader.cross.repeat_interleave(8, 0)
    expected = score[:, 0].repeat_interleave(8, 0)
    public = tensor((2 * bits - 1).reshape(-1, 5)).float()
    used = (old["slot"][..., None] == np.arange(8)).any(axis=2)
    extra = catalog["agree"] & ~used
    eq(extra.sum(-1), 1)
    eq((extra & catalog["support"][:, None]).any(), False)
    missing = extra.argmax(-1)
    out = {
        "missing": missing,
        "fingerprint": fingerprint(writer),
        "scores": score.cpu().numpy(),
    }
    times = []
    for name in ARMS:
        start = perf_counter()
        rule = old["slot"][:, 0, 0] if name == "common" else missing[:, int(name[-1])]
        permit = tensor(rule[:, None] == np.arange(8)).repeat_interleave(8, 0)
        values, reads = [], []
        for i in range(0, len(t), 16):
            ix = slice(i, i + 16)

            def current(pair, index=ix):
                return reader(pair[:, 0], known[index])[:, 0]

            logits, raw = execute(
                net,
                block,
                t[ix],
                b[ix],
                ids,
                current,
                writer,
                public[ix],
                permit[ix],
                True,
            )
            values.append(logits)
            reads.append(raw)
        torch.testing.assert_close(torch.cat(reads), expected, rtol=0, atol=1e-9)
        out[name] = torch.cat(values).cpu().numpy().reshape(-1, 8, 2)
        if name == "common":
            eq(out[name], old["best0"])
        times.append(perf_counter() - start)
        print("capture", name, round(times[-1], 3), flush=True)
    eq(fingerprint(writer), old["fingerprint"])
    out["timing"] = np.array(times)
    return out


def run(name, path, root, out, device="cuda"):
    import rtm_failure_log_read as checkpoint

    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    j = d.MODELS.index(name)
    n = 8363 + j
    dest = out / d.file(n, name).name
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    start = perf_counter()
    files = (
        d.p.p.p.last.previous.file(8240 + j, name),
        d.p.DEST,
        d.DEST,
        d.p.file(8351 + j, name),
    )
    pins = [d.PINS[8240 + j], d.PINS[8350], d.PINS[8362], d.PINS[8351 + j]]
    prior, v, catalog, old = [
        d.io.load(root / f.name, pin) for f, pin in zip(files, pins, strict=True)
    ]
    net, tok, rev, mapped = checkpoint.reader(name, path, out)
    if (
        net.training
        or any(t.requires_grad for t in net.parameters())
        or rev != json.loads((root / files[0].name).read_text())["revision"]
    ):
        raise ValueError("Frozen backbone required")
    net.to(device)
    ver = [t._version for t in net.parameters()]
    data = collect(net, tok, v, prior, catalog, old, device)
    if ver != [t._version for t in net.parameters()] or not all(
        np.isfinite(x).all() for x in data.values()
    ):
        raise ValueError("Invalid capture")
    d.io.save(
        dest,
        {
            "run": n,
            "registration": d.REG,
            "sources": pins,
            "name": name,
            "revision": rev,
            "mapped": mapped,
            "hardware": torch.cuda.get_device_name() if device == "cuda" else "CPU",
            "device": device,
            "torch": str(torch.__version__),
            "seconds": perf_counter() - start,
            "arms": ARMS,
            "layout": "Rerun one common write and capture each remaining fourth candidate. Require identical inputs, readers and common logits.",
        },
        data,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(s) for s in sys.argv[2:5]), *sys.argv[5:])
