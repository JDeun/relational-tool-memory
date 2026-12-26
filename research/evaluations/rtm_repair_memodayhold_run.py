"""R8393/94. Reuse the learned weights on fresh matched accounts without refitting."""

import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_failure_log_read as checkpoint
import rtm_repair_memodayhold_data as src
import rtm_repair_memodaypair_data as prior
import rtm_repair_memodaypair_layer as layer
import rtm_repair_memomatrix_live as live
import torch
from rtm_repair_memodaypair_run import REVISIONS, clock, requests
from rtm_repair_memomatrix_tail import MultiTail, days_ids


def frozen(path, width, archive, device):
    net = layer.base.Direct() if path == "direct" else layer.base.Adapter(width)
    net.memory = layer.Revision()
    params = {
        key: torch.from_numpy(archive[path + "_" + key.replace(".", "_")])
        for key in net.state_dict()
    }
    net.load_state_dict(params, strict=True)
    return net.eval().requires_grad_(False).to(device)


@torch.no_grad()
def capture(tail, tok, d, device, archive):
    base, _ = live.collect(tail, tok, d["general"], device)
    rec, lines = live.collect(tail, tok, d["prompts"], device)
    tokens = np.array(
        [line + [-1] * (max(map(len, lines)) - len(line)) for line in lines]
    )
    np.testing.assert_array_equal(tokens, archive["tokens"])
    for key, x in rec.items():
        np.testing.assert_allclose(
            x.cpu().numpy(), archive["native_" + key], rtol=0, atol=0.003
        )
    data = layer.dataset(d, device, False)
    idx = torch.arange(len(data[0]) * 84, device=device)
    outputs, times, nets = [], [], {}
    for path in layer.PATHS:
        net = nets[path] = frozen(path, tail.width, archive, device)
        start = clock(device)
        values = []
        for rows in idx.split(512):
            prompt, args = requests(data, rows)
            out, _, _ = layer.response(net, tail, layer.pick(rec, prompt), args, path)
            values.append(out)
        outputs.append(torch.cat(values))
        times.append(clock(device) - start)
        print(path, times[-1], flush=True)
    logits = torch.stack(outputs, 1).reshape(len(data[0]), 21, 4, 3, 4)
    raw, forced = checks(tail, lines, rec, nets, data, logits, base)
    control = live.general(tail, tok, d["general"], device, base, forced)
    raw.update(
        logits=logits.cpu().numpy(),
        testTime=np.array(times),
        control=control,
        tokens=tokens,
    )
    return raw


def checks(tail, lines, rec, nets, data, logits, base):
    device = data[0].device
    # Exercise all sixteen two-answer branches across the prompt set.
    row = torch.arange(120, device=device)
    item = (row // 2) % 4
    idx = row * 84 + (5 + (row // 8) % 16) * 4 + item
    prompt, args = requests(data, idx)
    sub = layer.pick(rec, prompt)
    expected = logits.reshape(-1, 3, 4)[idx]
    values, norms = [], []
    for arm, path in enumerate(layer.PATHS[:2]):
        _, delta, _ = layer.response(nets[path], tail, sub, args, path)
        result, norm = live.validate(
            tail, lines, prompt, delta, expected[:, arm], external=arm == 1
        )
        values.append(result)
        norms.append(norm)
    # Overwrite a bad day in the raw receipt slot, recompute both snapshots.
    ledger = list(args)
    ledger[3] = args[3].clone()
    ledger[3][:, 1] = args[3][:, 1].roll(1, 1)
    bad, _, _ = layer.response(nets["internal"], tail, sub, ledger, "internal")
    ledger[3].copy_(args[3])
    restored, _, _ = layer.response(nets["internal"], tail, sub, ledger, "internal")
    if (restored - expected[:, 0]).abs().max() > 0.003:
        raise ValueError("Restoration failed")
    _, forced, _ = layer.response(nets["internal"], tail, base, args, "internal")
    return {
        "liveRows": idx.cpu().numpy(),
        "live": np.stack(values, 1),
        "norm": np.stack(norms, 1),
        "restore": restored.cpu().numpy(),
        "stale": bad.cpu().numpy(),
    }, forced


@torch.no_grad()
def run(name, path, root, out, device="cuda"):
    start = perf_counter()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    j = src.MODELS.index(name)
    n = 8393 + j
    dest = out / src.file(n, name).name
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    d = src.io.load(root / src.file(8392, "data").name, src.PINS[8392])
    if set(d) != {"a", "h", "first", "second", "general", "prompts"}:
        raise ValueError("Unexpected input")
    archive = src.io.load(root / prior.file(8384 + j, name).name, src.PINS[8384 + j])
    net, tok, rev, mapped = checkpoint.reader(name, path, out)
    if (
        net.training
        or any(t.requires_grad for t in net.parameters())
        or rev != REVISIONS[j]
    ):
        raise ValueError("Unexpected checkpoint")
    net.to(device)
    ids = days_ids(tok)
    params = list(net.parameters())
    versions = [t._version for t in params]
    raw = capture(MultiTail(net, ids), tok, d, device, archive)
    if versions != [t._version for t in params] or not all(
        np.isfinite(x).all() for x in raw.values()
    ):
        raise ValueError("Changed parameters or nonfinite trace")
    src.io.save(
        dest,
        {
            "run": n,
            "registration": src.REG,
            "sources": [src.PINS[8392], src.PINS[8384 + j]],
            "name": name,
            "revision": rev,
            "mapped": mapped,
            "device": device,
            "hardware": torch.cuda.get_device_name() if device == "cuda" else "CPU",
            "torch": str(torch.__version__),
            "seconds": perf_counter() - start,
            "ids": ids,
            "arms": layer.PATHS,
            "layout": "Account x branch (prior then four single then sixteen paired) x four targets x three frozen readers x four days. Even accounts English, odd Korean. Disabled drift, forced KL and both top tokens on general prompts. Seconds.",
        },
        raw,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(s) for s in sys.argv[2:5]), *sys.argv[5:])
