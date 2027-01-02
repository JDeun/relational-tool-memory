"""R6800/01. Calibrate source weights and isolate odd dependence on memory."""

import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_repair_centered_data as src
import rtm_repair_pivot_run as prior
import torch

mod = prior.mod
LAYOUT = "Seven banks internal, prior, flat, episode, relation, bad, restored. Signed input orientations + and - for each, then displays, condition, population, path and A/B. Fifteen balanced margins in arm order. Timing by batch is preparation, all bank operations, then paired reads in bank order. Direct seconds separate three algebraic controls and the conditional linear combination, excluding shared features and derivative preparation. Live errors for off and plus/minus internal."


def calibrate(alpha, derivative, target):
    w = derivative.abs()
    if (
        w.shape != alpha.shape
        or w.ndim != 2
        or target.shape != w.shape[:1]
        or not (w.sum(1) > 0).all()
        or (target.abs() > 1).any()
        or (alpha.abs() > 1).any()
    ):
        raise ValueError("Invalid attention, derivative or focus")
    avg = (w * alpha).sum(1) / w.sum(1)
    return target[:, None] + 0.5 * (1 - target.abs())[:, None] * (alpha - avg[:, None])


def mix(alpha):
    return torch.stack((1 + alpha, 1 - alpha), 1) * 0.5


class Centered(mod.Pivot):
    def mix(self, mass):
        raw = mod.gate(mass, self.reference)
        return mix(calibrate(raw, self.derivative, self.target)).to(mass)


def read_bank(reader, r, v, parts, z, width=8):
    b, n = parts.shape[:2]
    if n % width:
        raise ValueError("Incomplete history batch")
    slot = reader.expanded(width)
    shift = r.repeat_interleave(width, dim=0)

    def weights(a):
        return mix(a).repeat_interleave(width, dim=0)

    beta = weights(z["beta"])
    flat = weights(reader.target[:, None].expand_as(z["beta"]))
    base = weights(z["alpha"])
    times = []

    def pair(h, w=beta):
        start = perf_counter()
        e = mod.values(v, h).flatten(0, 1)
        y = torch.stack(
            [slot.read(shift, sign * e, fixed=w)[0] for sign in (1, -1)], dim=1
        )
        times.append(perf_counter() - start)
        return y.reshape(b, width, 2, 2).transpose(1, 2)

    rows = []
    for h in parts.split(width, dim=1):
        items = [
            pair(h),
            pair(h, base),
            pair(h, flat),
            pair(h * h.new_tensor([1, 0])),
            pair(h * h.new_tensor([0, 1])),
        ]
        bad = h.clone()
        bad[:, :, 0] *= -1
        items.append(pair(bad))
        bad[:, :, 0] *= -1
        items.append(pair(bad))
        rows.append(torch.stack(items, 1))
    return torch.cat(rows, dim=3), torch.tensor(times, dtype=torch.float64).reshape(
        -1, len(src.BANK)
    ).sum(0)


@torch.no_grad()
def measure(reader, f, order, history, full):
    start = perf_counter()
    r, v, z = mod.prepare(reader, f, order)
    reader.derivative = z["derivative"]
    reader.target = torch.tanh(0.5 * f.double())
    z["beta"] = calibrate(z["alpha"], reader.derivative, reader.target)
    pre = perf_counter()
    logits, times = read_bank(reader, r, v, history, z)
    elapsed = perf_counter() - pre
    z["logits"] = logits.reshape(len(f), 7, 2, 2, 2, 16, 2)
    if full:
        values = mod.values(v, history[:, :1])[:, 0]
        checks = []
        for shift, write, want, mass in (
            (torch.zeros_like(r), 0 * values, z["off"], "massBase"),
            (r, values, logits[:, 0, 0, 0], "massRead"),
            (r, -values, logits[:, 0, 1, 0], "massRead"),
        ):
            y, w, _ = reader.live(shift, write)
            checks.append(
                torch.stack(
                    ((y - want).abs().amax(1), (w - z[mass]).abs().flatten(1).amax(1)),
                    1,
                )
            )
        z["live"] = torch.stack(checks, 1)
    total = torch.cat(
        (torch.tensor([pre - start, elapsed], dtype=torch.float64), times)
    )
    return {k: x.detach().cpu().numpy() for k, x in z.items()}, total.numpy()


def finish(a, h, f):
    raw = a["logits"].transpose(1, 2, 0, 3, 4, 5, 6)
    a["logits"] = raw
    y = raw.astype(float)
    diff = y[..., 0] - y[..., 1]
    margins = 0.5 * (diff[:, :, 0::2] - diff[:, :, 1::2])
    odd = 0.5 * (margins[:, 0] - margins[:, 1])

    def baseline(key):
        logits = a[key].astype(float)
        value = prior.balanced(logits[:, 0] - logits[:, 1])
        return np.broadcast_to(value[:, None, None, None], h.shape[:4])

    off = baseline("off")
    empty = baseline("empty")
    direct, cost = prior.controls(
        {
            "empty": np.zeros_like(a["empty"]),
            "alpha": a["beta"],
            "derivative": a["derivative"],
        },
        h,
        f,
    )
    zero = (h.sum(-1) == 0).all(-1)
    odd = np.where(zero, off, odd)
    direct[-1] = np.where(zero, off, direct[-1])
    a["margin"] = np.concatenate(
        (
            np.stack(
                [
                    odd[0],
                    margins[1, 0],
                    margins[0, 0],
                    odd[1],
                    odd[2],
                    off,
                    empty,
                    *odd[3:],
                ]
            ),
            direct,
        )
    )
    return cost


def run(name, model, root, out):
    return prior.execute(
        name, model, root, out, src, 6799, measure, finish, LAYOUT, reader_cls=Centered
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(s) for s in sys.argv[2:]))
