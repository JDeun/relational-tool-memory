"""Choose one cause per interpretation and destination mode at each write."""

import json

import rtm_repair_memodaydory_clearheathkite as previous
import torch

SEEDS = range(366501001, 366501009)


def normalized(x):
    total = x.sum((3, 4), keepdim=True)
    return x / total.clamp_min(1.0e-100)


def small_score(u, v):
    # Work within one interpretation and destination mode. No 9-by-10 expansion.
    m = normalized(u.permute(0, 2, 3, 1, 4))
    mass = m.sum(4)
    delta = m - mass[..., None] * m.sum(3, keepdim=True)
    gram = v @ v.transpose(3, 4)
    denom = mass * (1 - mass)
    score = ((delta @ gram) * delta).sum(4).clamp_min(0) / denom.clamp_min(1.0e-100)
    return torch.where(denom > 0, score, 0.0), mass


def full_score(w):
    m = normalized(w.permute(0, 2, 4, 1, 3))
    mass = m.sum(4)
    other = (m.sum(3, keepdim=True) - m).clamp_min(0)
    right = other.sum(4)
    a = m / mass[..., None].clamp_min(1.0e-100)
    b = other / right[..., None].clamp_min(1.0e-100)
    return mass * right * (a - b).square().sum(4), mass


class Pick:
    def __init__(self, kind):
        self.kind = kind

    def choose(self, s, m, old):
        assert s.shape == m.shape == (len(old), 2, 2, 9)
        assert s.min() >= 0 and s.max() <= 0.5 + 1.0e-9
        if self.kind == "anti":
            s = -s
        if self.kind == "heaviest":
            s = m
        if self.kind == "global_cause":
            s = s.mean((1, 2), keepdim=True).expand_as(s)
        best = s.amax(-1)
        idx = (s >= best[..., None] - 1.0e-12).to(torch.int8).argmax(-1)
        if self.kind == "stick":
            val = s.gather(-1, old[..., None]).squeeze(-1)
            idx = torch.where(val >= 0.5 * best - 1.0e-12, old, idx)
        return idx

    def small(self, u, v, old):
        return self.choose(*small_score(u, v), old)

    def dense(self, w, old):
        return self.choose(*full_score(w), old)


class Dynamic(previous.Cause):
    def fit(self, *args):
        training = super().fit(*args)
        training["dynamic"] = True
        self.select = Pick("main")
        return training

    def controls(self, data, core, p, ids, z, errors):
        alt = {}
        for key in ("anti", "heaviest", "global_cause", "stick"):
            score = Pick(key)
            v = previous.run(data, core, p, ids, select=score)
            compare = previous.run(data, core, p, ids, dense=True, select=score)
            previous.match(v, compare, errors)
            alt[key] = v[0]
        return alt


def study(seeds):
    return previous.study(seeds, Dynamic())


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
