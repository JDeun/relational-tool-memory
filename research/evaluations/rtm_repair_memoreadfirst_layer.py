"""Materialize only allowed records inside the pre-write hook."""

import numpy as np
import torch
from rtm_repair_memobindroles_layer import Binding, pool
from rtm_repair_memodiscount_layer import Discount
from rtm_repair_memopair_support import table
from rtm_repair_memoplaceone_layer import _hidden, _write
from rtm_repair_memoreadfirst_mass import weights


class Frozen(Binding):
    def __init__(self, prior):
        torch.nn.Module.__init__(self)
        for key in ("directions", "center", "threshold"):
            self.register_buffer(key, torch.from_numpy(prior[key]))


class Values(Discount):
    def attention(self, h, x, arm):
        if arm == "slot":
            return super().attention(h, x, arm)
        if arm not in ("pool", "winner"):
            raise ValueError("Unknown value readout")
        a = x[:, 5:13]
        if arm == "winner":
            a = torch.nn.functional.one_hot(a.argmax(1), 8).float()
        return a.reshape(-1, 4, 2)


class Store:
    def __init__(self, raw):
        self.raw = raw
        self.reads = []

    def fetch(self, ix, bit):
        if not len(ix) or not ((ix >= 0) & (ix < 128)).all():
            raise ValueError("Invalid lookup")
        self.reads.append(ix.copy())
        raw = self.raw
        choice = raw["partialchoice"][ix]
        prob = weights(
            raw["sim"][ix], raw["observed"][ix], choice, np.full(len(ix), bit, int)
        )
        profile = np.column_stack(
            [
                raw["partialpeaks"][ix, 0],
                2 * table()[1::2, choice].T - 1,
                np.full(len(ix), 2 * bit - 1),
            ]
        )
        return profile, prob


def delayed(net, block, model, gate, store, seq, bounds, requests, bits, bit, arm):
    readings = []

    def stamp(_, args, kwargs):
        if readings:
            raise ValueError("Duplicate edit")
        h = _hidden(args, kwargs)
        obs = pool(h, bounds)
        scores, cos, enabled = gate(obs)
        ix = torch.where(enabled)[0]
        fetched = torch.full((len(seq),), -1, device=h.device, dtype=torch.long)
        prob = torch.zeros(len(seq), 8, device=h.device, dtype=torch.float64)
        delta = torch.zeros_like(h[:, -1], dtype=torch.float32)
        if ix.numel():
            # Neither similarity nor previous actions enter the gate.
            before = len(store.reads)
            profile, mass = store.fetch(requests[ix.cpu().numpy()], bit)
            if len(store.reads) != before + 1:
                raise ValueError("Untracked read")
            fetched[ix] = torch.as_tensor(store.reads[-1], device=h.device)
            prob[ix] = torch.as_tensor(mass, device=h.device)
            x = torch.cat(
                [
                    bits[ix],
                    torch.as_tensor(profile, device=h.device, dtype=torch.float32),
                ],
                1,
            )
            if arm != "slot":
                x[:, 5:13] = prob[ix].float()
            delta[ix] = model(h[ix, -1], x, arm).sum(1)
        readings.append((scores, cos, enabled, fetched, prob))
        return _write(args, kwargs, h, delta)

    with block.register_forward_pre_hook(stamp, with_kwargs=True):
        logits = (
            net(input_ids=seq, use_cache=False, logits_to_keep=1).logits[:, -1].float()
        )
    return logits, readings[0]
