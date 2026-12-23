"""R9193. Prefix-shared causal Qwen run for training source-conditioned heads."""

import sys
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter

import numpy as np
import qwen35_checkpoint as q
import rtm_repair_memodaylater_data as data
import torch
from rtm_repair_memodaylater_layer import LaterMemory, edit, prompt
from rtm_repair_memodaypacked_layer import GENERAL


class Stop(Exception):
    """Read the result immediately after the 20th block."""


def run(net, tokens):
    layers = net.model.language_model.layers
    state = {}
    kw = {}

    def capture(i):
        def remember(module, args, kwargs, out):
            if i == 16 or i == 17 or i == 19:
                state[i] = out
            if i >= 17:
                kw[i] = dict(kwargs, past_key_values=None, use_cache=False)
            if i == 19:
                raise Stop

        return remember

    with ExitStack() as stack:
        for i in range(16, 20):
            stack.enter_context(
                layers[i].register_forward_hook(capture(i), with_kwargs=True)
            )
        try:
            net(input_ids=tokens, use_cache=False, logits_to_keep=1)
        except Stop:
            pass
    if sorted(state) != [16, 17, 19] or sorted(kw) != [17, 18, 19]:
        raise ValueError("Incomplete prefix capture")
    return state, kw


def propagate(layers, h, kw, row, col):
    h = layers[17](h, **kw[17])
    first = h[row, col]
    h = layers[18](h, **kw[18])
    return first, layers[19](h, **kw[19])[row, col]


def general(net, tok, mem):
    def predict(ids):
        return net(input_ids=ids, use_cache=False, logits_to_keep=1).logits[0, -1]

    rows = []
    for text, _, _ in GENERAL:
        ids = torch.tensor([tok(text, add_special_tokens=True).input_ids])
        y = predict(ids)
        with edit(
            net.model.language_model.layers[16], None, None, None, None, mem, None, None
        ):
            z = predict(ids)
        rows.append(torch.stack([(y - z).abs().max(), y.argmax(), z.argmax()]))
    return torch.stack(rows).numpy()


@torch.no_grad()
def capture(net, tok, bank, training):
    layers = net.model.language_model.layers
    if [layer.block_type for layer in layers[16:20]] != ["linear_attention"] * 3 + [
        "full_attention"
    ]:
        raise ValueError("Unexpected attention layout")
    mem = LaterMemory()
    signs = []
    for right in bank["right"]:
        mem.update(torch.from_numpy(bank["left"]), torch.from_numpy(right))
        signs.append(mem.relation.numpy().copy())
    prefix = "train_" if training else ""
    result = {
        k: np.empty((64, 4, 1024), np.float32) for k in ("a", "b", "z17", "z18", "z20")
    }
    for k in ("h18", "h20"):
        result[k] = np.empty((2, 64, 4, 1024), np.float32)
    result["direction"] = np.stack(signs)
    result["positions"] = np.empty((64, 4, 4), np.int64)
    errors = np.empty((32, 2, 3))
    check = np.empty((2, 3))
    seconds = np.empty(32)
    for i in range(32):
        begin = perf_counter()
        sl = slice(2 * i, 2 * i + 2)
        items = [
            prompt(tok, j, bank[prefix + "questions"][j], reports)
            for j in (2 * i, 2 * i + 1)
            for reports in bank[prefix + "reports"][j]
        ]
        lines = [p + s for p, s, _, _ in items]
        width = max(map(len, lines))
        tokens = torch.tensor(
            [line + [line[-1]] * (width - len(line)) for line in lines]
        )
        pos = torch.tensor(
            [[a, b, len(p) - 1, len(p) + len(s) - 1] for p, s, a, b in items]
        )
        result["positions"][sl] = pos.reshape(2, 4, 4).numpy()
        row = torch.arange(len(items))
        a, b, e, col = pos.T
        slots = torch.arange(2 * i, 2 * i + 2).repeat_interleave(4)
        raw, kw = run(net, tokens)
        h = raw[16]
        for key, tensor in (
            ("a", h[row, a]),
            ("b", h[row, b]),
            ("z17", h[row, col]),
            ("z18", raw[17][row, col]),
            ("z20", raw[19][row, col]),
        ):
            result[key][sl] = tensor.reshape(2, 4, -1).numpy()
        for branch, sign in enumerate((1, -1)):
            tenant = (mem.relation[0, slots] != sign).long()
            changed = mem.shift(h, row, a, b, e, slots, tenant)
            diff = (changed - h).abs()
            diff[row, e] = 0
            expected = h[row, e] + sign * (h[row, a] - h[row, b]) / 2
            errors[i, branch] = [
                diff.max().item(),
                (changed[row, e] - expected).abs().max().item(),
                (changed[row, col] - h[row, col]).abs().max().item(),
            ]
            z18, z20 = propagate(layers, changed, kw, row, col)
            result["h18"][branch, sl] = z18.reshape(2, 4, -1).numpy()
            result["h20"][branch, sl] = z20.reshape(2, 4, -1).numpy()
            if i == 0:
                with edit(layers[16], row, a, b, e, mem, slots, tenant):
                    actual, _ = run(net, tokens)
                check[branch] = [
                    (actual[16] - changed).abs().max().item(),
                    (actual[17][row, col] - z18).abs().max().item(),
                    (actual[19][row, col] - z20).abs().max().item(),
                ]
        seconds[i] = perf_counter() - begin
        if i % 4 == 3:
            print(
                "Training" if training else "Test",
                i + 1,
                round(seconds[: i + 1].sum(), 1),
                "s",
                check.max(),
                flush=True,
            )
    result.update(errors=errors, check=check, seconds=seconds)
    if not training:
        from rtm_repair_memodaylater_cache import cache_probe

        probes = []
        for slot in (0, 1, 32, 33):
            parts = prompt(tok, slot, bank["questions"][slot], bank["reports"][slot, 0])
            probes.append(cache_probe(net, *parts, mem, slot))
            print("Split", slot, probes[-1][1], flush=True)
        result["split"] = np.stack([z[0] for z in probes])
        result["cache"] = np.stack([z[1] for z in probes])
        result["general"] = general(net, tok, mem)
    return result


def main(path, dest, training=True):
    n = 9193 if training else 9195
    out = dest / data.file(n, "train" if training else "qwen").name
    if out.exists() or out.with_suffix(".npz").exists():
        raise FileExistsError(out)
    if training:
        bank = data.training() | data.experience()
    else:
        bank = data.read(9192)
        data.read(9194)
    torch.set_num_threads(4)
    net, tok = q.load_checkpoint(path)
    versions = [p._version for p in net.parameters()]
    output = capture(net, tok, bank, training)
    if versions != [p._version for p in net.parameters()] or not all(
        np.isfinite(v).all() for v in output.values()
    ):
        raise ValueError("Nonfinite data or changed model parameters")
    deps = (9155,) if training else (9192, 9194)
    data.io.save(
        out,
        {
            "run": n,
            "registration": data.REG,
            "sources": [data.PINS[k] for k in deps],
            "revision": q.REVISION,
            "torch": str(torch.__version__),
            "threads": 4,
            "device": "cpu",
            "layout": "Paired source ends a,b at block 17. z17,z18,z20 unedited later answer token; h18,h20 one memory edit, A then B. End indices A/B/marker/answer. Maximum other, marker and future state errors; first-batch full-entry checks. Seconds include all branches. Test has split cache probes A/B/off and unbound next-token logits check.",
        },
        output,
    )


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
