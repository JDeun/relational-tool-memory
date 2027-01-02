"""R9118. Observe a frozen Qwen layer on earlier reports before reading test text."""

import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import qwen35_checkpoint as q
import rtm_repair_memodayreflect_data as data
import rtm_repair_memodayreflect_linear as linear
import rtm_repair_memodaythin_layer as layer
import torch


class Stop(Exception):
    """Return after the 17th block."""


def forward(net, ids, edit=None):
    blocks = net.model.language_model.layers
    if len(blocks) != 24 or blocks[16].block_type != "linear_attention":
        raise ValueError("Require Qwen linear attention at block 17")
    width = max(map(len, ids))
    tokens = torch.tensor([line + [line[-1]] * (width - len(line)) for line in ids])
    row = torch.arange(len(ids))
    col = torch.tensor([len(line) - 1 for line in ids])
    saved = []

    def before(module, args, kwargs):
        h = args[0]
        saved.append((h.clone(), dict(kwargs, past_key_values=None, use_cache=False)))
        if edit is not None:
            return (edit(h, row, col), *args[1:]), kwargs

    def after(module, args):
        saved.append(args[0][row, col])
        raise Stop

    with (
        blocks[16].register_forward_pre_hook(before, with_kwargs=True),
        blocks[17].register_forward_pre_hook(after),
    ):
        try:
            net(input_ids=tokens, use_cache=True, logits_to_keep=1)
        except Stop:
            pass
    if len(saved) != 2:
        raise ValueError("Missing 16 or 17")
    (h, kwargs), y = saved
    return h, kwargs, y, row, col


def batch(tok, questions, reports, i):
    slots = torch.arange(2 * i, 2 * i + 2).repeat_interleave(4)
    ids = [
        layer.prompt(tok, j, questions[j], s)
        for j in range(2 * i, 2 * i + 2)
        for s in reports[j]
    ]
    return ids, slots


def apply(h, row, col, delta):
    out = h.clone()
    out[row, col] = h[row, col] + delta
    return out


@torch.no_grad()
def capture(net, tok, obs, refs):
    result = {}
    times = np.zeros((2, 32))
    checks = np.zeros((2, 32))
    errs = np.zeros(2)
    start = perf_counter()
    for j, prefix in enumerate(("a", "b")):
        left = []
        right = []
        minus = []
        for b in range(32):
            tic = perf_counter()
            ids, _ = batch(tok, obs["questions"][j], obs["reports"][j], b)
            h, kwargs, y, row, col = forward(net, ids)
            x = h[row, col]
            left.append(x)
            right.append(y)
            if j:
                shift = linear.shift(x.numpy().reshape(2, 4, -1), result)
                delta = torch.from_numpy(shift).float().reshape(8, -1)
                updated = net.model.language_model.layers[16](
                    apply(h, row, col, delta), **kwargs
                )[row, col]
                minus.append(updated)
                if b == 0:

                    def write(z, r, c, d=delta):
                        return apply(z, r, c, d)

                    _, _, full, _, _ = forward(net, ids, write)
                    errs[1] = (full - updated).abs().max().item()
                    if not torch.equal(full, updated):
                        raise ValueError("Signed replay diverged")
            times[j, b] = perf_counter() - tic
            checks[j, b] = float(
                np.max(np.abs(y.numpy() - refs[j][2 * b : 2 * b + 2].reshape(8, -1)))
            )
            if checks[j, b] > 1e-4:
                raise ValueError("Pre-existing state changed")
            if b % 8 == 7:
                print(
                    "training",
                    prefix,
                    b + 1,
                    round(perf_counter() - start, 1),
                    flush=True,
                )
        result[prefix + "16"] = torch.cat(left).view(64, 4, -1).numpy()
        result[prefix + "17"] = torch.cat(right).view(64, 4, -1).numpy()
        if j == 0:
            result.update(linear.fit(result["a16"], 2 * obs["labels"][0] - 1, "axis"))
        else:
            result["bminus"] = torch.cat(minus).view(64, 4, -1).numpy()
    return result | {
        "seconds": times,
        "oldError": checks,
        "fullError": np.array(errs[1]),
    }


def main(path, dest):
    out = dest / data.file(9118, "train").name
    if out.exists() or out.with_suffix(".npz").exists():
        raise FileExistsError(out)
    obs = data.read(9117)
    refs = (data.old.read(9066)["states"], data.first.read(9077)["states"])
    torch.set_num_threads(4)
    net, tok = q.load_checkpoint(path)
    versions = [v._version for v in net.parameters()]
    result = capture(net, tok, obs, refs)
    if versions != [v._version for v in net.parameters()] or not all(
        np.isfinite(x).all() for x in result.values()
    ):
        raise ValueError("Invalid training capture")
    data.io.save(
        out,
        {
            "run": 9118,
            "registration": data.REG,
            "sources": [data.PINS[n] for n in (9066, 9077, 9117)],
            "revision": q.REVISION,
            "torch": str(torch.__version__),
            "device": "cpu",
            "layout": "A and B, hidden states after 16 and 17; B negative branch uses a reflection learned on A. Positive branch is the original state. Error to prior layer 17 captures and first-batch negative replay vs full forward. Elapsed seconds per batch include checks.",
        },
        result,
    )


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
