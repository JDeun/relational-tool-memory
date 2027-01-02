"""A closed loop that decides from a neutral state before recalling dormant deltas."""

import json

import numpy as np
import rtm_repair_memodaydory_pinewoodskua as u
import torch
from rtm_repair_memodaydory_pinewoodskua import a
from rtm_repair_memodaydory_rubycoastrobin import MASS, step

SEEDS = range(326701001, 326701009)


def train(first, coef, n=8):
    return u.train(first, coef, n)


def routes():
    p = u.routes()
    p["original"] = ("gated", "original", 1.0)
    for k in ("retain", "conflict", "fade", "clear"):
        p[k] = ("gated", k, 1.0)
    return p


def accept(mode, flag, g):
    return abs(flag) == 1 or (
        abs(flag) == 2
        and (
            mode in ("retain", "fade")
            or (mode == "scalar" and g * flag > 0)
            or (mode == "conflict" and g * flag < 0)
        )
    )


class State(u.State):
    def __init__(self, p, ar, core, w, mode, ratio):
        self.kind = mode
        self.special = (
            mode in ("scalar", "retain", "conflict", "fade", "clear") and len(w) == 96
        )
        super().__init__(
            p,
            ar,
            core,
            w,
            "scalar" if self.special or mode == "original" else mode,
            ratio,
        )
        if self.special:
            self.h = np.zeros((10, 1))
            self.probe = True

    def read(self, features):
        if not self.special:
            return super().read(features)
        value, flag = self.h[:9], self.h[9, 0]
        zero = np.zeros_like(value)
        self.h = value if abs(flag) == 1 else zero
        self.force = None
        super().read(features)
        g = self.gain
        self.restore = bool(g and abs(flag) == 2 and accept(self.kind, flag, g))
        self.h = value if g and accept(self.kind, flag, g) else zero
        self.force = g
        y, new, logits = super().read(features)
        self.force = None
        if not g:
            new = value * {"fade": 0.5, "clear": 0.0}.get(self.kind, 1.0)
        marker = np.sign(g) if g else 2 * np.sign(flag)
        return y, np.vstack((new, [[marker]])), logits


def forward(
    data, core, w, mode, ratio, trace=None, losses=None, examples=None, gates=None
):
    if mode == "original":
        mode = "clear_original"
    if mode not in ("scalar", "retain", "conflict", "fade", "clear") or len(w) != 96:
        return u.forward(
            data,
            core,
            w,
            "scalar" if mode == "clear_original" else mode,
            ratio,
            trace,
            losses,
            examples,
            gates,
        )
    p = data[0]
    state = p[:, None] * p.new_tensor(MASS)[None, :, None, None, None]
    h = p.new_zeros((len(p), 9, 1))
    flag = p.new_zeros(len(p))
    policy = w[80:].reshape(1, 8, 2).expand(len(p), 8, 2)
    ans = []
    for t in range(20):
        active = flag.abs() == 1
        lookup = h * active[:, None, None]
        phi = step(data, core, w, "scalar", ratio, state, lookup, t, policy)[3]
        score = phi @ w[80:].view(8, 2)
        size = score.max(1).values.clamp(0.0, 0.002) / 0.002
        g = torch.where(score[:, 0] >= score[:, 1], size, -size)
        if gates is not None:
            gates.append(g)
        mask = {
            "scalar": g * flag > 0,
            "retain": flag != 0,
            "conflict": g * flag < 0,
            "fade": flag != 0,
            "clear": flag == 0,
        }[mode]
        keep = (g != 0) & (active | ((flag.abs() == 2) & mask))
        override = torch.zeros_like(policy)
        override[:, 0, 0] = g * 0.002
        override[:, 0, 1] = -g * 0.002
        state, new, y, *_ = step(
            data, core, w, "scalar", ratio, state, h * keep[:, None, None], t, override
        )
        h = torch.where(
            (g == 0)[:, None, None], h * {"fade": 0.5, "clear": 0.0}.get(mode, 1.0), new
        )
        flag = torch.where(g == 0, flag.sign() * 2, g.sign())
        if trace is not None:
            trace.append(
                (
                    state[0].numpy(),
                    torch.cat([h[0], flag[:1, None]]).numpy(),
                    y[0].numpy(),
                )
            )
        ans.append(y)
    return torch.stack(ans, 1)


class Track:
    def __init__(self, p, ar, models, bank):
        self.usage = []

    def step(self, t, obs, bank, pred):
        ref = bank["memory"]
        self.usage.append([ref.gain, int(ref.restore)])

    def finish(self, out, rows):
        out["restored"] = [x[1] for x in self.usage]
        assert np.max(abs(np.array(out["gains"]) - np.array(self.usage)[:, 0])) < 1e-10


def run(*args, **kw):
    return u.run(
        *args,
        observer=Track,
        **({"paths_fn": routes, "cls": State, "execute": forward} | kw),
    )


def study(seeds):
    return a.study(
        seeds, train=train, run=run, paths_fn=routes, cls=State, execute=forward
    )


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
