"""R9120. Run the actual memory intervention before block 17, and stop there."""

import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import qwen35_checkpoint as q
import rtm_repair_memodayreflect_data as data
import torch
from rtm_repair_memodaypacked_layer import GENERAL, _edited
from rtm_repair_memodayreflect_train import batch, forward
from rtm_repair_memodaytenantflip_layer import Memory
from torch import nn


class Reflect(Memory):
    """Reuse the address-checked join of four observations, replacing its writer."""

    def __init__(self, obs):
        nn.Module.__init__(self)
        for name in ("loc", "sd", "w", "bias"):
            self.register_buffer(name, torch.from_numpy(obs["axis_" + name]))
        self.register_buffer("first", torch.empty(2, 64, 2, dtype=torch.long))
        self.register_buffer("second", torch.empty(2, 64, 2, 2, dtype=torch.long))
        self.register_buffer("relation", torch.zeros(2, 64))
        self.ready = False

    def read(self, x, lang):
        z = (x.double() - self.loc[lang]) / self.sd[lang]
        return (z * self.w[lang]).sum(-1) + self.bias[lang]

    def forward(self, x, slot=None, tenant=None):
        if slot is None and tenant is None:
            return x
        if (
            not self.ready
            or slot is None
            or tenant not in (0, 1)
            or torch.any((slot < 0) | (slot >= 64))
        ):
            raise ValueError("Unbound or unknown relation")
        lang = slot % 2
        f = self.read(x, lang)
        sign = self.relation[tenant, slot]
        amount = (sign - 1) * f / self.w[lang].square().sum(-1)
        return x + (amount[:, None] * self.sd[lang] * self.w[lang]).float()


def general(net, tok, mem):
    rows = []
    block = net.model.language_model.layers[16]
    for question, _, _ in GENERAL:
        ids = torch.tensor([tok(question, add_special_tokens=True).input_ids])
        before = net(input_ids=ids, use_cache=False, logits_to_keep=1).logits[0, -1]
        after = _edited(net, block, ids, lambda v, _: mem(v), 0)
        p = before.double().log_softmax(-1)
        kl = (p.exp() * (p - after.double().log_softmax(-1))).sum()
        rows.append(
            torch.stack(
                [(before - after).abs().max(), kl, before.argmax(), after.argmax()]
            )
        )
    return torch.stack(rows).numpy()


def branch(mem, slots, t):
    def apply(h, row, col):
        out = h.clone()
        out[row, col] = mem(h[row, col], slots, t)
        return out

    return apply


@torch.no_grad()
def capture(net, tok, obs):
    mem = Reflect(obs)
    left = torch.from_numpy(obs["left"])
    direction = []
    for right in obs["right"]:
        mem.update(left, torch.from_numpy(right))
        direction.append(mem.relation.clone().numpy())
    shape = (64, 4, 1024)
    x16 = torch.empty(shape)
    y17 = torch.empty(shape)
    signed = torch.empty((2, *shape))
    changed = torch.empty_like(signed)
    error = np.zeros((32, 2, 3))
    check = np.zeros(2)
    elapsed = np.zeros((32, 3))
    started = perf_counter()
    for b in range(32):
        tic = perf_counter()
        ids, slots = batch(tok, obs["questions"], obs["reports"], b)
        h, kwargs, plain, row, col = forward(net, ids)
        x = h[row, col]
        target = slice(2 * b, 2 * b + 2)
        x16[target] = x.view(2, 4, -1)
        y17[target] = plain.view(2, 4, -1)
        elapsed[b, 0] = perf_counter() - tic
        for t in (0, 1):
            tic = perf_counter()
            apply = branch(mem, slots, t)
            edited = apply(h, row, col)
            raw = net.model.language_model.layers[16](edited, **kwargs)[row, col]
            elapsed[b, t + 1] = perf_counter() - tic
            signed[t, target] = raw.view(2, 4, -1)
            reflected = edited[row, col]
            changed[t, target] = reflected.view(2, 4, -1)
            sign = mem.relation[t, slots]
            lang = slots % 2
            error[b, t, 0] = (
                (mem.read(reflected, lang) - sign * mem.read(x, lang))
                .abs()
                .max()
                .item()
            )
            error[b, t, 1] = (mem(reflected, slots, t) - x).abs().max().item()
            error[b, t, 2] = ((raw - plain) * (sign > 0)[:, None]).abs().max().item()
            if b == 0:
                _, _, full, _, _ = forward(net, ids, apply)
                check[t] = (full - raw).abs().max().item()
        if b % 8 == 7:
            print("held out", b + 1, round(perf_counter() - started, 1), flush=True)
    return {
        "x16": x16.numpy(),
        "y17": y17.numpy(),
        "signed": signed.numpy(),
        "changed": changed.numpy(),
        "direction": np.stack(direction),
        "error": error,
        "check": check,
        "seconds": elapsed,
        "general": general(net, tok, mem),
    }


def main(path, dest):
    out = dest / data.file(9120, "qwen").name
    if out.exists() or out.with_suffix(".npz").exists():
        raise FileExistsError(out)
    obs = data.read(9119)
    torch.set_num_threads(4)
    net, tok = q.load_checkpoint(path)
    versions = [v._version for v in net.parameters()]
    result = capture(net, tok, obs)
    if versions != [v._version for v in net.parameters()] or not all(
        np.isfinite(x).all() for x in result.values()
    ):
        raise ValueError("Invalid signed responses")
    data.io.save(
        out,
        {
            "run": 9120,
            "registration": data.REG,
            "sources": [data.PINS[9119]],
            "revision": q.REVISION,
            "torch": str(torch.__version__),
            "device": "cpu",
            "layout": "Original 16 and 17, reflected 16 and intervened 17 by tenant, language and report. Memory initialized with all three evidence phases, final phase equal to clean. Max errors by batch and tenant for sign identity, double reflection, positive branch output. Independent full forward checks. General unbound full-vocabulary drift, KL and top tokens. Shared prefix incl. 17 then each tenant block replay, seconds.",
        },
        result,
    )


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
