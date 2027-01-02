"""R8435/36. Reuse the learned weights on fresh matched accounts without refitting."""

import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_failure_log_read as checkpoint
import rtm_repair_memodaypair_data as prior
import rtm_repair_memodaypair_layer as layer
import rtm_repair_memodaytree_data as src
import rtm_repair_memomatrix_live as live
import torch
from rtm_repair_memodayhold_run import frozen
from rtm_repair_memodaypair_run import REVISIONS, clock
from rtm_repair_memomatrix_tail import MultiTail, days_ids


def inputs(tensors, index):
    a, h, item, lang = tensors
    row = index[:, 0]
    probe = index[:, [1, 3]]
    answer = torch.nn.functional.one_hot(index[:, [2, 4]], 4).float()
    prompt = item[row] - 2 + lang[row] * 6
    return prompt, (a[row], h[row], probe, answer, item[row])


@torch.no_grad()
def capture(tail, tok, d, device, archive):
    base, _ = live.collect(tail, tok, d["general"], device)
    rec, lines = live.collect(tail, tok, d["prompts"], device)
    tokens = np.array(
        [line + [-1] * (max(map(len, lines)) - len(line)) for line in lines]
    )
    np.testing.assert_array_equal(tokens, archive["tokens"])
    for k, v in rec.items():
        np.testing.assert_allclose(
            v.cpu().numpy(), archive["native_" + k], rtol=0, atol=0.003
        )
    a, h, item, lang = (
        torch.as_tensor(d[k], device=device, dtype=torch.long)
        for k in ("a", "h", "item", "korean")
    )
    tensors = (
        torch.nn.functional.one_hot(a, 4).float(),
        torch.nn.functional.one_hot(h, 4).float(),
        item,
        lang,
    )
    n = len(a)
    paths = torch.arange(256, device=device)
    paths = paths[(paths // 64) != (paths // 4) % 4]
    codes = torch.stack(
        [paths // 64, (paths // 16) % 4, (paths // 4) % 4, paths % 4], 1
    )
    index = torch.cat(
        [
            torch.arange(n, device=device).repeat_interleave(192)[:, None],
            codes.repeat(n, 1),
        ],
        1,
    )
    if tuple(index.shape) != (n * 192, 5):
        raise AssertionError("Missing hypothetical path")
    values, times, nets = [], [], {}
    for path in layer.PATHS:
        net = nets[path] = frozen(path, tail.width, archive, device)
        start = clock(device)
        blocks = []
        for block in index.split(512):
            prompt, args = inputs(tensors, block)
            y, _, _ = layer.response(net, tail, layer.pick(rec, prompt), args, path)
            blocks.append(y)
        values.append(torch.cat(blocks))
        times.append(clock(device) - start)
        print(path, len(index), times[-1], flush=True)
    logits = torch.stack(values, 1)
    check = (
        torch.arange(120, device=device) * 192
        + torch.arange(120, device=device) * 37 % 192
    )
    ids = index[check]
    prompt, args = inputs(tensors, ids)
    sub = layer.pick(rec, prompt)
    direct, norm = [], []
    for j, path in enumerate(layer.PATHS[:2]):
        _, delta, _ = layer.response(nets[path], tail, sub, args, path)
        out, size = live.validate(
            tail, lines, prompt, delta, logits[check, j], external=bool(j)
        )
        direct.append(out)
        norm.append(size)
    ledger = list(args)
    ledger[3] = args[3].clone()
    ledger[3][:, 1] = args[3][:, 1].roll(1, 1)
    stale, _, _ = layer.response(nets["internal"], tail, sub, ledger, "internal")
    ledger[3].copy_(args[3])
    restored, _, _ = layer.response(nets["internal"], tail, sub, ledger, "internal")
    if (restored - logits[check, 0]).abs().max() > 0.003:
        raise ValueError("Restoration drift")
    _, force, _ = layer.response(nets["internal"], tail, base, args, "internal")
    control = live.general(tail, tok, d["general"], device, base, force)
    return {
        "codes": codes.cpu().numpy(),
        "logits": logits.reshape(n, 192, 3, 4).cpu().numpy(),
        "off": rec["logits"][item - 2 + lang * 6].cpu().numpy(),
        "testTime": np.array(times),
        "check": check.cpu().numpy(),
        "live": np.stack(direct, 1),
        "norm": np.stack(norm, 1),
        "restore": restored.cpu().numpy(),
        "stale": stale.cpu().numpy(),
        "control": control,
    }


@torch.no_grad()
def run(name, path, root, out, device="cuda"):
    start = perf_counter()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    j = src.MODELS.index(name)
    n = 8435 + j
    dest = out / src.file(n, name).name
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    d = src.io.load(root / src.file(8434, "data").name, src.PINS[8434])
    if set(d) != {"a", "h", "item", "korean", "general", "prompts"}:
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
            "sources": [src.PINS[8434], src.PINS[8384 + j]],
            "name": name,
            "revision": rev,
            "mapped": mapped,
            "device": device,
            "hardware": torch.cuda.get_device_name() if device == "cuda" else "CPU",
            "torch": str(torch.__version__),
            "seconds": perf_counter() - start,
            "ids": ids,
            "arms": layer.PATHS,
            "layout": "Account by 192 possible distinct two-SKU paths by internal, external and direct frozen reader by day. No actual responses. Four-code order is first query, reply, second query, reply. Live checks on 120 sampled paths. Timing covers batches of hypothetical paths.",
        },
        raw,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(s) for s in sys.argv[2:5]), *sys.argv[5:])
