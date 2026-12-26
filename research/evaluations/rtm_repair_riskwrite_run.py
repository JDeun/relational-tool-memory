"""R6870/71. Train two conditional writes through a frozen final residual and language head."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_failure_log_read as checkpoint
import rtm_repair_pairwrite_data as common
import rtm_repair_riskwrite_data as src
import torch
from rtm_repair_riskwrite_replay import verify
from rtm_repair_riskwrite_train import encode, fit
from torch.nn import functional as F

io, PINS = src.io, src.PINS


@torch.no_grad()
def ordinary(net, tok):
    return torch.cat(
        [
            net(
                input_ids=tok(s, return_tensors="pt").input_ids,
                use_cache=False,
                logits_to_keep=1,
            )
            .logits[:, -1]
            .clone()
            for s in common.ORDINARY
        ]
    )


@torch.no_grad()
def capture(net, tok, prompts, ids, writes=None):
    module = net.model.language_model.norm
    rows = [None] * len(prompts)
    output = torch.empty((len(prompts), 2))
    for idx, tokens in checkpoint.batches(tok, prompts):

        def hook(_layer, args, idx=idx):
            hidden = args[0]
            for i, r in enumerate(idx):
                if rows[r] is not None:
                    raise ValueError("Repeated visit")
                rows[r] = hidden[i, -1].clone()
            if writes is None:
                return None
            y = hidden.clone()
            y[:, -1] += writes[idx]
            return (y, *args[1:])

        h = module.register_forward_pre_hook(hook)
        try:
            y = net(input_ids=tokens, use_cache=False, logits_to_keep=1).logits[
                :, -1, ids
            ]
        finally:
            h.remove()
        output[idx] = y
    return torch.stack(rows), output


class Adapter:
    def __init__(self, net, h, ids):
        text = net.model.language_model
        self.h = h
        self.norm = text.norm
        self.head = net.lm_head.weight[ids].detach().clone()
        self.bias = (
            torch.zeros(2)
            if net.lm_head.bias is None
            else net.lm_head.bias[ids].detach().clone()
        )
        self.cap = float(getattr(text.config, "final_logit_softcapping", None) or 0.0)
        self.eps = float(
            getattr(
                self.norm,
                "variance_epsilon",
                getattr(self.norm, "eps", text.config.rms_norm_eps),
            )
        )
        self.gain = (
            self.norm(torch.ones_like(h[:1]))[0] * (1 + self.eps) ** 0.5
        ).detach()
        self.dir = F.normalize(self.head * self.gain, dim=-1) * torch.tensor(
            [[1.0], [-1.0]]
        )
        self.mag = 0.05 * h.norm(dim=-1, keepdim=True)
        z = h.clone().requires_grad_(True)
        scores = self.logits(z)
        self.grad = torch.autograd.grad((scores[:, 0] - scores[:, 1]).sum(), z)[
            0
        ].detach()

    def logits(self, h):
        u = F.linear(self.norm(h), self.head, self.bias)
        return self.cap * torch.tanh(u / self.cap) if self.cap else u

    def shift(self, row, scaled):
        return (scaled @ self.dir) * self.mag[row]

    def predict(self, row, scaled):
        h = self.h[row]
        w = self.shift(row, scaled)
        y = self.logits(h + w) - self.logits(h - w)
        return 0.5 * (y[:, 0] - y[:, 1])

    @torch.no_grad()
    def evaluate(self, record, row, x, bad, restored):
        t = torch.from_numpy(record["internal"])
        d = torch.from_numpy(record["direct"])
        values = []
        for i in range(0, len(row), 512):
            sl = slice(i, i + 512)
            r = row[sl]
            f = encode(t, x[sl])
            values.append(
                torch.stack(
                    [
                        self.predict(r, f),
                        (self.grad[r] * self.shift(r, f)).sum(-1),
                        4 * encode(d, x[sl]).sum(-1),
                        self.predict(r, f * f.new_tensor([1.0, 0.0])),
                        self.predict(r, f * f.new_tensor([0.0, 1.0])),
                        self.predict(r, encode(t, bad[sl])),
                        self.predict(r, encode(t, restored[sl])),
                    ],
                    -1,
                )
            )
        return torch.cat(values).numpy()

    def packet(self):
        return {
            k: v.detach().numpy()
            for k, v in {
                "hidden": self.h,
                "grad": self.grad,
                "head": self.head,
                "bias": self.bias,
                "gain": self.gain,
            }.items()
        } | {"eps": np.asarray(self.eps), "cap": np.asarray(self.cap)}


def run(name, folder, root, out):
    torch.set_num_threads(4)
    start = perf_counter()
    j = src.MODELS.index(name)
    n = 6870 + j
    dest = out / src.file(n, name).name
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    data = io.load(root / src.INPUT.name, PINS[6869])
    meta = root / common.file(6845 + j, name).name
    if io.sha(meta) != PINS[6845 + j]:
        raise ValueError("Backbone metadata changed")
    net, tok, rev, mapped = checkpoint.reader(name, folder, out)
    if (
        rev != json.loads(meta.read_text())["revision"]
        or net.training
        or any(p.requires_grad for p in net.parameters())
    ):
        raise ValueError("Unexpected checkpoint")
    versions = [p._version for p in net.parameters()]
    ids, prefix = checkpoint.alternatives(tok)
    ordinary0 = ordinary(net, tok)
    h, base = capture(net, tok, data["prompt"], ids)
    if h.dtype != torch.float32 or h.shape[0] != 24:
        raise ValueError("Unexpected final state")
    reader = Adapter(net, h, ids)
    result = reader.packet()
    result["base"] = base.numpy()
    print(
        "cache",
        tuple(h.shape),
        reader.cap,
        reader.eps,
        round(perf_counter() - start, 2),
        flush=True,
    )

    def field(k):
        return torch.from_numpy(data[k][j]).float()

    train = field("train")
    r = torch.from_numpy(data["trainRow"][j]).long()
    target = field("label")
    rows = torch.from_numpy(data["row"][j]).long()
    idx = rows[:, :, None, :, None].expand(2, 128, 3, 8, 2).reshape(-1)
    inputs = [field(k).reshape(-1, 4) for k in ("test", "bad", "restored")]
    records = []
    times = []
    for seed in src.FITS:
        tic = perf_counter()
        params = fit(reader.predict, train, r, target, seed)
        t = perf_counter()
        params["scores"] = reader.evaluate(params, idx, *inputs).reshape(
            2, 128, 3, 8, 2, 7
        )
        times.append([t - tic, perf_counter() - t])
        records.append(params)
        print("fit", seed, times[-1], flush=True)
    result.update({k: np.stack([v[k] for v in records]) for k in records[0]})
    np.testing.assert_array_equal(result["scores"][..., 0], result["scores"][..., 6])
    # One example per prompt, chosen without target outcomes. Re-execute both signs.
    live = torch.arange(24)
    choose = torch.tensor(
        [int(torch.nonzero(idx == k)[0, 0]) if (idx == k).any() else -1 for k in live]
    )
    sample = inputs[0][choose.clamp_min(0)].clone()
    sample[choose < 0] = sample.new_tensor([0.5, -0.5, 0.25, 0.1])
    w = reader.shift(live, encode(torch.from_numpy(records[0]["internal"]), sample))
    checked = []
    for sign in (1, -1):
        h2, y = capture(net, tok, data["prompt"], ids, sign * w)
        torch.testing.assert_close(h, h2, rtol=0, atol=0)
        checked.append(y)
    ordinary1 = ordinary(net, tok)
    result.update(
        liveRow=live.numpy(),
        liveIndex=choose.numpy(),
        liveWrite=w.numpy(),
        live=torch.stack(checked, 1).numpy(),
        ordinaryError=(ordinary0 - ordinary1).abs().amax(-1).numpy(),
        timing=np.array(times),
    )
    audit = verify(result)
    if (
        versions != [p._version for p in net.parameters()]
        or result["ordinaryError"].max() > 0.002
        or not all(np.isfinite(v).all() for v in result.values())
    ):
        raise ValueError("Invalid bypass or training outcome")
    print("verify", audit, flush=True)
    io.save(
        dest,
        {
            "run": n,
            "registration": src.REG,
            "sources": [PINS[6869], PINS[6845 + j]],
            "name": name,
            "seeds": src.FITS,
            "revision": rev,
            "mapped": mapped,
            "ids": ids,
            "prefix": prefix,
            "seconds": perf_counter() - start,
            "layout": "RMS input and effective gain, A/B head, gradient and full live checks per question. For liveIndex -1 the check uses [0.5,-0.5,0.25,0.1] only for arithmetic verification. Scores by seed, panel, batch, transfer, task, observed XOR and internal, tangent, direct, episode, relation, bad, restored. Batch records all sample indices and loss records internal then direct BCE. Timing covers training both arms and evaluation in seconds.",
        },
        result,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(s) for s in sys.argv[2:]))
