"""R8024/25. Write one observed result before the question and decode the raw JSON tail."""

import json
import sys
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_repair_memolane_data as original
import rtm_repair_memolane_layer as layer
import torch
from rtm_repair_memolane_generate import decode


def encode(tok, d):
    def part(s, first=False):
        return list(tok(str(s), add_special_tokens=first).input_ids)

    ids = [part(t) for t in ("0", "1", "?")]
    if (
        any(
            len(seq) != 1 or tok.decode(seq) != t
            for seq, t in zip(ids, "01?", strict=True)
        )
        or len({row[0] for row in ids}) != 3
    ):
        raise ValueError("Required three distinct single tokens")
    sep = part("\n")
    batches = defaultdict(list)
    for i in range(0, 32, 2):
        left = part(d["left"][i], True)
        if d["left"][i] != d["left"][i + 1] or d["fresh"][i] == d["fresh"][i + 1]:
            raise ValueError("Unpaired receipt")
        for t in (0, 1):
            text = d["right"][i, t]
            if not text.startswith("\n") or text != d["right"][i + 1, t]:
                raise ValueError("Unpaired request")
            rest = sep + part(text[1:])
            for row in (i, i + 1):
                actual = left + ids[int(d["fresh"][row])] + rest
                blank = left + ids[2] + rest
                batches[t, len(left), len(actual)].append((row, actual, blank))
    return batches, len(sep), np.array(ids).ravel()


@torch.no_grad()
def capture(net, tok, d, device):
    layers = net.model.language_model.layers
    index = len(layers) // 3
    block = layers[index]
    batches, nsep, symbols = encode(tok, d)
    width = max(length for t, pos, length in batches)
    tokens = np.full((32, 2, 2, width), -1, np.int64)
    pos = np.zeros((32, 2), int)
    contrast = np.zeros((16, 2, 3), float)
    restore = np.zeros((32, 2), float)
    seconds = np.zeros((2, 3), float)
    movement = np.zeros((32, 2), float)
    outputs = {}
    for (t, k, length), rows in batches.items():
        print("task", t, "length", length, "rows", len(rows), flush=True)
        for off in range(0, len(rows), 8):
            group = rows[off : off + 8]
            idx, observed, masked = zip(*group, strict=True)
            idx = np.array(idx)
            np.testing.assert_array_equal(idx[::2] + 1, idx[1::2])
            if np.any(idx[::2] % 2):
                raise ValueError("Pair split")
            x = torch.tensor(masked, device=device)
            y = torch.tensor(observed, device=device)
            slots = torch.full((len(group), 1), k, device=device, dtype=torch.long)
            tokens[idx, t, :, :length] = np.stack([masked, observed], 1)
            pos[idx, t] = k
            cutoff = k + 1 + nsep
            clean = layer.capture(net, x[:, :cutoff], block, slots)
            receipt = layer.capture(net, y[:, :cutoff], block, slots)
            movement[idx, t] = (
                (receipt - clean).float().norm(dim=-1).flatten().cpu().numpy()
            )
            self_logits = (
                layer.logits(net, x, block, slots, clean).float().cpu().numpy()
            )
            for arm, (prompt, args) in enumerate(
                [(x, ()), (y, ()), (x, (block, slots, receipt))]
            ):
                start = perf_counter()
                raw = decode(net, tok, prompt, *args)
                seconds[t, arm] += perf_counter() - start
                logits = raw.pop("logits")
                if not arm:
                    restore[idx, t] = np.abs(logits - self_logits).max(1)
                    for v in raw.values():
                        np.testing.assert_array_equal(v[::2], v[1::2])
                contrast[idx[::2] // 2, t, arm] = np.abs(
                    logits[::2] - logits[1::2]
                ).max(1)
                for key, v in raw.items():
                    if key not in outputs:
                        outputs[key] = np.empty(
                            (32, 2, 3, *v.shape[1:]),
                            object if key == "suffix" else v.dtype,
                        )
                    outputs[key][idx, t, arm] = v
    outputs["suffix"] = outputs["suffix"].astype(str)
    if (restore > 0.003).any() or (contrast[:, :, 0] > 0.003).any():
        raise ValueError("Control logits differ")
    return dict(
        **outputs,
        contrast=contrast,
        restore=restore,
        tokens=tokens,
        position=pos,
        symbols=symbols,
        secondsByTask=seconds,
        movement=movement,
        block=np.array(index),
    )


@torch.no_grad()
def run(name, path, root, out, device="cuda", *, p=original, base=8023):
    import rtm_failure_log_read as checkpoint

    start = perf_counter()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    j = p.MODELS.index(name)
    n = base + 1 + j
    dest = out / p.file(n, name).name
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    d = p.io.load(root / p.DEST.name, p.PINS[base])
    dispatch = root / f"rtm-autoresearch-{6899 + j}-prefix-repair-dispatch-{name}.json"
    p.io.load(dispatch, p.PINS[6899 + j])
    reference = json.loads(dispatch.read_text())
    net, tok, rev, mapped = checkpoint.reader(name, path, out)
    if (
        net.training
        or any(t.requires_grad for t in net.parameters())
        or reference["name"] != name
        or reference["revision"] != rev
    ):
        raise ValueError("Unexpected backbone")
    net.to(device)
    params = list(net.parameters())
    versions = [t._version for t in params]
    raw = capture(net, tok, {k: d[k] for k in ("left", "right", "fresh")}, device)
    if versions != [t._version for t in params] or not all(
        np.isfinite(x).all() for x in raw.values() if x.dtype.kind == "f"
    ):
        raise ValueError("Changed model or invalid trace")
    p.io.save(
        dest,
        {
            "run": n,
            "registration": p.REG,
            "sources": [p.PINS[base], p.PINS[6899 + j]],
            "name": name,
            "revision": rev,
            "mapped": mapped,
            "arms": p.ARMS,
            "device": device,
            "hardware": torch.cuda.get_device_name() if device == "cuda" else "CPU",
            "torch": str(torch.__version__),
            "seconds": perf_counter() - start,
            "layout": "Case, task, arm. Tokens for masked and text. Same slot reused on every forward. Contrast is max absolute first logit difference over the vocabulary in each pair. Restore compares full blank to original prefix-slot replay. Times exclude capture and control.",
        },
        raw,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(s) for s in sys.argv[2:5]), *sys.argv[5:])
