"""R9130. Read actual WAL traces into memory and test graded signs inside Qwen."""

import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import qwen35_checkpoint as q
import rtm_repair_memodaybeliefline_data as data
import rtm_repair_memodayreflect_data as source
import torch
from rtm_repair_memodayreflect_qwen import Reflect
from rtm_repair_memodayreflect_train import batch, forward


class Weighted(Reflect):
    """Keep historical rows, the last eight changes and their conditional weights."""

    def __init__(self, fit, table):
        super().__init__(fit)
        self.register_buffer("trace", torch.zeros(8, 3, dtype=torch.long))
        self.register_buffer("posterior", torch.from_numpy(table["posterior"]))
        self.register_buffer("ranks", torch.from_numpy(table["ranks"]))
        self.register_buffer("trust", torch.ones(32, dtype=torch.float64))
        self.update(torch.from_numpy(fit["left"]), torch.from_numpy(fit["right"][0]))

    def ingest(self, order, log):
        value = torch.as_tensor(log, dtype=torch.long)
        code = int((value[:, 1] * (1 << torch.arange(7, -1, -1))).sum())
        if not torch.equal(torch.as_tensor(order)[self.ranks[code]], value[:, 0]):
            raise ValueError("Unexpected probe path")
        self.trace.copy_(value)
        self.trust[torch.as_tensor(order)] = (
            torch.round(torch.round(4 * (1 - 2 * self.posterior[code]), decimals=12))
            / 4
        )

    def transform(self, x, slots, coefficient):
        lang = slots % 2
        f = self.read(x, lang)
        amount = (coefficient - 1) * f / self.w[lang].square().sum(-1)
        return x + (amount[:, None] * self.sd[lang] * self.w[lang]).float()

    def forward(self, x, slots=None, tenant=None):
        if slots is None and tenant is None:
            return x
        if (
            tenant not in (0, 1)
            or slots is None
            or torch.any((slots < 0) | (slots >= 64))
        ):
            raise ValueError("Invalid binding")
        return self.transform(
            x, slots, self.relation[tenant, slots] * self.trust[slots // 2]
        )


@torch.no_grad()
def capture(net, tok, fit, table, obs):
    module = Weighted(fit, table)
    states = torch.empty(9, 64, 4, 1024)
    chosen = torch.empty(4, 64, 4, 1024)
    levels = torch.empty(4, 32, dtype=torch.int64)
    seconds = np.zeros((32, 14))
    initial = perf_counter()
    block = net.model.language_model.layers[16]
    for i in range(32):
        tic = perf_counter()
        ids, slots = batch(tok, fit["questions"], fit["reports"], i)
        h, kw, plain, row, col = forward(net, ids)
        x = h[row, col]
        window = slice(2 * i, 2 * i + 2)
        seconds[i, 0] = perf_counter() - tic
        for j in range(9):
            tic = perf_counter()
            value = module.transform(x, slots, (j - 4) / 4)
            out = h.clone()
            out[row, col] = value
            z = block(out, **kw)[row, col]
            states[j, window] = z.view(2, 4, -1)
            seconds[i, j + 1] = perf_counter() - tic
            if j == 8 and not torch.equal(z, plain):
                raise ValueError("Identity mismatch")
        for j in range(4):
            tic = perf_counter()
            module.ingest(obs["order"][0], obs["log"][0, j, 15])
            levels[j] = (module.trust * 4).long()
            out = h.clone()
            out[row, col] = module(x, slots, 0)
            z = block(out, **kw)[row, col]
            chosen[j, window] = z.view(2, 4, -1)
            seconds[i, 10 + j] = perf_counter() - tic
        if i % 8 == 7:
            print("weighted", i + 1, round(perf_counter() - initial, 2), flush=True)
    return {
        "states": states.numpy(),
        "chosen": chosen.numpy(),
        "levels": levels.numpy(),
        "seconds": seconds,
    }


def main(path, dest):
    out = dest / data.file(9130, "qwen").name
    if out.exists() or out.with_suffix(".npz").exists():
        raise FileExistsError(out)
    fit = source.read(9119)
    table, obs = data.read(9128), data.read(9129)
    torch.set_num_threads(4)
    net, tok = q.load_checkpoint(path)
    versions = [v._version for v in net.parameters()]
    result = capture(net, tok, fit, table, obs)
    if versions != [v._version for v in net.parameters()] or not all(
        np.isfinite(x).all() for x in result.values()
    ):
        raise ValueError("Invalid graded-sign capture")
    data.io.save(
        out,
        {
            "run": 9130,
            "registration": data.REG,
            "sources": [data.PINS[n] for n in (9119, 9128, 9129)],
            "revision": q.REVISION,
            "torch": str(torch.__version__),
            "device": "cpu",
            "layout": "Frozen 17th outputs for nine scalar levels (-4 to 4 in quarters). Four additional passes use tenant zero after a real history and eight observed changes from layout 0, map index 15 in each regime. Seconds by batch for prefix incl. plain 17, nine replays and four independent live memory buffer updates.",
        },
        result,
    )


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
