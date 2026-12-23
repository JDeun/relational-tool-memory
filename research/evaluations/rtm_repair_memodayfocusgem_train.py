"""R9310. Capture two-question Gemma 4 E2B states before the per-layer input."""

import hashlib
import json
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodayfocuspair_data as focus
from rtm_prefix_locks import PINS

REG = "ed0a574a6ab57dfc50d19eafcb20023dc0931a0d"
REVISION = "433813a669639fd7eaa83155828e9000ed357d53"
NAMES = ("train", "fit", "gemma", "policy", "score", "verify")
WIDTH = 1536
# Same E2B pins as rtm_carry_online_current_alarm_port, without unrelated model imports.
FILES = {
    "config.json": "e5faef0dd1a8f2437f6010721146b85433eaa90e679ef011e803c7ffefae73b8",
    "model.safetensors": "76dc84a5a805a2c8b91e9ccc00b8dbf8f4a99bf0d56ab25832f6e6addd4f7f57",
    "rtm-source.json": "a0401a8a875f9ae6838b1343d7d280f3a2888ec917e0a932ca64ff1c6579e736",
    "tokenizer.json": "9cad58a1ba9824a35574be51e8c9dcc2164a662cdfe56b1b008e06a231f80f0b",
}


def file(n, label):
    if n not in range(9310, 9316) or label != NAMES[n - 9310]:
        raise ValueError("Unknown Gemma paired stage")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayfocusgem-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 9310]), PINS[n])


def _checkpoint(path):
    for name, expected in FILES.items():
        with (path / name).open("rb") as source:
            actual = hashlib.file_digest(source, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"Gemma checkpoint mismatch for {name}")
    source = json.loads((path / "rtm-source.json").read_text())
    if source["revision"] != REVISION:
        raise ValueError("Unexpected Gemma checkpoint revision")


def _load(path):
    import torch
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    _checkpoint(path)
    local = {"local_files_only": True, "trust_remote_code": False}
    tok = AutoTokenizer.from_pretrained(path, **local)
    net = (
        AutoModelForImageTextToText.from_pretrained(
            path,
            dtype=torch.float32,
            attn_implementation="eager",
            use_safetensors=True,
            **local,
        )
        .eval()
        .requires_grad_(False)
        .cuda()
    )
    text = net.model.language_model
    block = text.layers[16]
    if (
        text.config.hidden_size != WIDTH
        or getattr(block, "enable_moe_block", False)
        or not getattr(block, "hidden_size_per_layer_input", 0)
        or any(
            p.requires_grad or not p.is_cuda or p.dtype != torch.float32
            for p in net.parameters()
        )
    ):
        raise ValueError("Expected the frozen FP32 Gemma E2B dense PLE block on CUDA")
    return net, tok


class _Captured(Exception):
    """Stop once the original residual has been added, before PLE or layer scaling."""


def through(net, tokens):
    block = net.model.language_model.layers[16]
    states = []

    def before(module, args):
        states.append(args[0])

    def after(module, args):
        states.append(args[0])
        raise _Captured

    with (
        block.pre_feedforward_layernorm.register_forward_pre_hook(before),
        block.per_layer_input_gate.register_forward_pre_hook(after),
    ):
        try:
            # Keep all sequence positions, including the shorter padded rows.
            net(input_ids=tokens, use_cache=False, logits_to_keep=0)
        except _Captured:
            pass
    if len(states) != 2 or any(x.shape[:2] != tokens.shape for x in states):
        raise ValueError("Expected one full sequence at each Gemma hook")
    return tuple(states)


@contextmanager
def route(block, mem, data=None):
    """Replace gate and value inputs, then change the skip after output normalization."""
    import torch

    state = []
    if data is not None:
        end, lookup, rows, slots, tenant = data
        cols = end[rows]

    def before(module, args):
        if data is None:
            state.append(None)
            return
        source = args[0][torch.arange(len(end), device=end.device), end]
        a, b = source[lookup]
        selected = mem.pick(a, b, slots, tenant)
        state.append((selected, (a + b) * 0.5, source[rows]))

    def replace(key):
        def hook(module, args):
            if data is None:
                return None
            inp = args[0].clone()
            # Bypass the capture hook while applying the very same Gemma norm.
            inp[rows, cols] = block.pre_feedforward_layernorm.forward(state[0][key])
            return (inp, *args[1:])

        return hook

    def residual(module, args, output):
        if data is None:
            return None
        selected, _, anchor = state[0]
        result = output.clone()
        result[rows, cols] += selected - anchor
        return result

    with (
        block.pre_feedforward_layernorm.register_forward_pre_hook(before),
        block.mlp.gate_proj.register_forward_pre_hook(replace(1)),
        block.mlp.up_proj.register_forward_pre_hook(replace(0)),
        block.post_feedforward_layernorm.register_forward_hook(residual),
    ):
        yield
    if len(state) != 1:
        raise ValueError("Missing or repeated Gemma feed-forward input")


def replay(block, x, z):
    """Check linearity at the down projection, before the nonlinear output norm."""
    norm = block.pre_feedforward_layernorm
    post = block.post_feedforward_layernorm
    mlp = block.mlp
    mean = x.mean(0)
    gate = mlp.act_fn(mlp.gate_proj(norm(mean)))
    up = mlp.up_proj(norm(x))
    projected = mlp.down_proj(gate * up)
    h = x + post(projected)
    off = mean + post(mlp(norm(mean)))
    original = x + post(mlp(norm(x)))
    errors = [
        (original - z).abs().max().item(),
        (projected.mean(0) - mlp.down_proj(gate * up.mean(0))).abs().max().item(),
    ]
    return h, off, errors


def _general(net, tok, mem, device):
    import torch
    from rtm_repair_replica_general import GENERAL

    block = net.model.language_model.layers[16]

    def run(tokens):
        return net(input_ids=tokens, use_cache=False, logits_to_keep=1).logits[0, -1]

    results = []
    for text, _, _ in GENERAL:
        tokens = torch.tensor(
            [tok(text, add_special_tokens=True).input_ids], device=device
        )
        before = run(tokens)
        with route(block, mem):
            after = run(tokens)
        results.append(
            torch.stack([(before - after).abs().max(), before.argmax(), after.argmax()])
        )
    return torch.stack(results).cpu().numpy()


def capture(net, tok, bank, training):
    import torch
    from rtm_repair_memodayfocuspair_train import anchors, indices, inputs
    from rtm_repair_memodaygate_layer import GateMemory

    device = next(net.parameters()).device
    block = net.model.language_model.layers[16]
    prefix = "train_" if training else ""
    mem = GateMemory()
    signs = []
    for right in bank["right"]:
        mem.update(torch.from_numpy(bank["left"]), torch.from_numpy(right))
        signs.append(mem.relation.numpy().copy())
    mem.to(device)
    out = {key: np.empty((2, 64, 4, WIDTH), np.float32) for key in ("x", "z", "h")}
    out.update(
        off=np.empty((64, 4, WIDTH), np.float32),
        direction=np.stack(signs),
        errors=np.empty((16, 2)),
        check=np.empty((2, 2)),
        positions=np.empty((64, 4), np.int64),
    )
    rows = torch.arange(16, device=device)
    for i in range(16):
        sl = slice(4 * i, 4 * (i + 1))
        tokens, end = inputs(tok, bank, prefix, 4 * i)
        out["positions"][sl] = end.reshape(4, 4).numpy()
        tokens, end = tokens.to(device), end.to(device)
        index = torch.from_numpy(bank[prefix + "index"][sl])
        lookup = indices(index).to(device)
        attn, post = through(net, tokens)
        x, z = attn[rows, end][lookup], post[rows, end][lookup]
        h, off, out["errors"][i] = replay(block, x, z)
        for key, values in (("x", x), ("z", z), ("h", h)):
            out[key][:, sl] = values.reshape(2, 4, 4, WIDTH).cpu().numpy()
        out["off"][sl] = off.reshape(4, 4, WIDTH).cpu().numpy()
        if i == 0:
            slots = torch.arange(4, device=device).repeat_interleave(4)
            targets = anchors(index).to(device)
            for j, sign in enumerate((1, -1)):
                tenant = (mem.relation[0, slots] != sign).long()
                data = end, lookup, targets, slots, tenant
                with route(block, mem, data):
                    _, actual = through(net, tokens)
                delta = (actual - post).abs()
                delta[rows, end] = 0
                out["check"][j] = [
                    (actual[targets, end[targets]] - h[j]).abs().max().item(),
                    delta.max().item(),
                ]
        if i % 4 == 3:
            print("Gemma train" if training else "Gemma test", i + 1, flush=True)
    if not training:
        out["general"] = _general(net, tok, mem, device)
    return out


def main(path, dest, training=True):
    import torch
    import transformers
    from rtm_repair_memodayfocusgpu_measure import exclusive

    stage = 9310 if training else 9312
    out = dest / file(stage, NAMES[stage - 9310]).name
    if out.exists() or out.with_suffix(".npz").exists():
        raise FileExistsError(out)
    if not training:
        read(9311)
    bank = focus.read(9267)
    exclusive()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    if torch.cuda.device_count() != 1 or torch.backends.cuda.matmul.allow_tf32:
        raise ValueError("Expected one CUDA device with TF32 disabled")
    net, tok = _load(path)
    versions = [p._version for p in net.parameters()]
    exclusive()
    with torch.inference_mode():
        raw = capture(net, tok, bank, training)
    torch.cuda.synchronize()
    exclusive()
    if versions != [p._version for p in net.parameters()] or not all(
        np.isfinite(value).all() for value in raw.values()
    ):
        raise ValueError("Mutated weights or nonfinite capture")
    io.save(
        out,
        {
            "run": stage,
            "registration": REG,
            "sources": [PINS[n] for n in ((9267,) if training else (9267, 9311))],
            "revision": REVISION,
            "device": torch.cuda.get_device_name(),
            "torch": str(torch.__version__),
            "cuda": torch.version.cuda,
            "transformers": transformers.__version__,
            "precision": torch.get_float32_matmul_precision(),
            "tf32": False,
            "layout": "Gemma E2B block 17 after attention, before the per-layer input. Shared gate, selected value and skip, down projection before output normalization checked for linearity. Two source interventions on the first context.",
        },
        raw,
    )


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
