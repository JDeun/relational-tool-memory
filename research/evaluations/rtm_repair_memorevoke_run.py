"""R8288–89. Record shuffled controls before inspecting which requests allow writing."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_repair_memorevoke_data as d
import torch
from rtm_repair_memodiscount_layer import Discount
from rtm_repair_memofollow_run import format_case
from rtm_repair_memopair_support import table
from rtm_repair_memoplaceone_run import forward
from rtm_repair_memosplit_run import fingerprint


def tokens(tok, base, plan, raw, part):
    test = part == "test"
    ix = plan[part + "Index"]
    pos = ix + 128 * int(test)
    # First displayed row other than the sole diagnostic. Training uses its old probe.
    if test:
        state = raw["states"]
        choice = raw["partialchoice"]
    else:
        a, b, c, e, q = base["bits"][:128].transpose(2, 0, 1)
        state = 4 * q + 2 * (a ^ b) + (c ^ e)
        choice = raw["choice"][:128]
    row = (state != choice[:, None]).argmax(1)[ix]
    seq = []
    for i, j, instruction in zip(pos, row, plan[part + "Text"], strict=True):
        request = format_case(
            base["language"][i], base["conditions"][i], base["bits"][i, j]
        )
        seq.append(tok(request + "\n" + instruction, add_special_tokens=True).input_ids)

    def encode(text):
        return list(tok(text, add_special_tokens=False).input_ids)

    suffix = encode('\n{"rush":')
    if len(suffix) < 5:
        suffix = encode("\nTool arguments") + suffix
    sep = encode("\n")
    if len(sep) != 1:
        raise ValueError("Unexpected padding")
    width = max(map(len, seq))
    fields = np.array([x + sep * (width - len(x)) + suffix for x in seq], np.int64)
    return fields, np.array(list(map(len, seq))), row


@torch.no_grad()
def collect(net, tok, base, plan, raw, prior, device):
    eq = np.testing.assert_array_equal
    block = net.model.language_model.layers[int(raw["layer"])]
    m = Discount(net.lm_head.weight.shape[-1])
    m.load_state_dict({k: torch.from_numpy(prior["slot_" + k]) for k in m.state_dict()})
    m = m.eval().requires_grad_(False).to(device)
    eq(fingerprint(m), raw["fingerprints"][0])
    out = {}
    ids = torch.as_tensor(raw["ids"], device=device)
    for key in ("train", "test"):
        seq, length, row = tokens(tok, base, plan, raw, key)
        out[key + "Length"] = length
        out[key + "Row"] = row
        out[key + "Tokens"] = seq
        query = []

        def hook(_, args, kwargs, query=query):
            h = args[0] if args else kwargs["hidden_states"]
            query.append(h[:, -1].clone())

        handle = block.register_forward_pre_hook(hook, with_kwargs=True)
        plain = []
        chunks = torch.as_tensor(seq, device=device).split(16)
        try:
            for batch in chunks:
                y = net(input_ids=batch, use_cache=False, logits_to_keep=1).logits[
                    :, -1
                ]
                if key == "test":
                    plain.append(y.float())
        finally:
            handle.remove()
        q = torch.cat(query)
        out[key + "Query"] = q.float().cpu().numpy()
        print("pre-write", key, seq.shape, flush=True)
    ix = plan["testIndex"]
    x = raw["x"][128 + ix, row].copy()
    x[:, 5:13] = raw["partialpeaks"][ix, 0]
    x[:, 13:17] = 2 * table()[1::2, raw["partialchoice"][ix]].T - 1
    base_logits = torch.cat(plain)
    out["base"] = base_logits.index_select(1, ids).cpu().numpy()
    out["first"] = base_logits.argmax(1).cpu().numpy()
    out["active"] = np.empty((256, 2, 2), np.float32)
    out["kl"] = np.empty((256, 2), float)
    out["after"] = np.empty((256, 2), np.int64)
    for reply in (0, 1):
        x[:, -1] = 2 * reply - 1
        future = []
        for j, (batch, inputs, ref) in enumerate(
            zip(chunks, torch.as_tensor(x, device=device).split(16), plain, strict=True)
        ):
            sl = slice(j * 16, j * 16 + 16)
            y = forward(
                net,
                block,
                m,
                "slot",
                inputs,
                batch,
                None,
                lambda h, future=future: future.append(h.clone()),
            )
            a = ref.double().log_softmax(-1)
            kl = (a.exp() * (a - y.double().log_softmax(-1))).sum(-1)
            if kl.min() < -1e-10:
                raise ValueError("Negative KL")
            out["kl"][sl, reply] = kl.clamp_min(0).cpu().numpy()
            out["active"][sl, reply] = y.index_select(1, ids).cpu().numpy()
            out["after"][sl, reply] = y.argmax(-1).cpu().numpy()
        if not torch.equal(torch.cat(future), q):
            raise ValueError("Changed query")
        print("applied", reply, flush=True)
    eq(fingerprint(m), raw["fingerprints"][0])
    return out


def run(name, path, root, out, device="cuda"):
    import rtm_failure_log_read as checkpoint

    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    j = d.MODELS.index(name)
    n = 8288 + j
    dest = out / d.file(n, name).name
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    start = perf_counter()
    files = (
        d.p.last.previous.file(8240 + j, name),
        d.p.DEST,
        d.p.file(8273 + j, name),
        d.DEST,
    )
    pins = [d.PINS[i] for i in (8240 + j, 8272, 8273 + j, 8287)]
    prior, base, raw, plan = [
        d.io.load(root / f.name, pin) for f, pin in zip(files, pins, strict=True)
    ]
    net, tok, rev, mapped = checkpoint.reader(name, path, out)
    if (
        net.training
        or any(t.requires_grad for t in net.parameters())
        or rev != json.loads((root / files[2].name).read_text())["revision"]
    ):
        raise ValueError("Frozen backbone required")
    net.to(device)
    ver = [t._version for t in net.parameters()]
    data = collect(net, tok, base, plan, raw, prior, device)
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
            "layout": "256 training and 256 held-out permission utterances shuffled separately, before any read. Store disabled logits and both responses for the same internal writer.",
        },
        data,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(s) for s in sys.argv[2:5]), *sys.argv[5:])
