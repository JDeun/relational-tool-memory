"""Learn one odds adjustment from downstream losses, keeping all queries fixed."""

import json

import rtm_repair_memodaydory_citrusbaytern as base
import torch
from rtm_repair_memodaydory_citrusbaytern import blocks

SEEDS = range(360301001, 360301009)


def train_batch(first, n, coef, core):
    data, skip, sealed, records, calls, _, _ = base.sample(first + 90000, n, coef, core)
    parts = base.archive(records, coef)
    when = [v[0] for v in calls]
    d = base.front(data, core, parts, when)
    x, _ = blocks.stream(data, core, parts)
    unverified, _ = blocks.stream(skip, core, parts)
    u = base.at_check(unverified, d)[:, 10]
    base_y = blocks.mix(x, x[..., 10])
    y = torch.eye(4, dtype=x.dtype)[base.targets(sealed, base_y)]
    return data, d, u, x, y


def inputs(d, u, v):
    a = d["features"]
    return torch.cat([a[:, :9], u[:, None], v[:, None], a[:, 11:]], 1)


def offset(w, f):
    return blocks.gate(f, w).tanh()


def change(q, g):
    weighted = q * g.exp()
    return weighted / (weighted + (1 - q))


def later(d):
    return torch.arange(20)[None, :] > d["stop"][:, None]


class Rule(base.Design):
    def choose(self, d, u, w, v):
        return change(v, offset(w, inputs(d, u, v)))

    def weight(self, d, u, params):
        return self.choose(d, u, params["write"], d["features"][:, 10])

    def predict(self, kind, data, core, d, u, x, w):
        v = d["features"][:, 10]
        if kind == "write":
            return base.run(data, core, d, self.choose(d, u, w, v))[0]
        if kind == "separate":
            return base.shifted(x, d, self.choose(d, u, w, v))
        if kind == "masked_fit":
            y = torch.full_like(v, 0.5)
            f = inputs(d, y, y)
            f[:, 8:13] = 0.5
            return base.run(data, core, d, change(y, offset(w, f)))[0]
        if kind == "post_only":
            q = change(x[..., 10], offset(w, inputs(d, u, v))[:, None])
            return blocks.mix(x, torch.where(later(d), q, x[..., 10]))
        raise ValueError(kind)

    def fit(self, first, n, core, coef):
        data, d, u, x, y = train_batch(first, n, coef, core)
        params, records = {}, {}
        mask = later(d)
        for tag in ("write", "separate", "masked_fit", "post_only"):

            def obj(w, kind=tag):
                prob = self.predict(kind, data, core, d, u, x, w)
                return blocks.cost(prob, y)[mask].mean()

            params[tag], records[tag] = blocks.fit(blocks.init(60), obj)
        return params, records, d["when"]

    def controls(self, data, core, d, u, params, x):
        v = d["features"][:, 10]
        out = {
            k: self.predict(k, data, core, d, u, x, w)
            for k, w in params.items()
            if k != "write"
        }
        g = offset(params["write"], inputs(d, u, v))
        alt = {
            "off_signal": self.choose(d, u, params["write"], u),
            "flip_signal": self.choose(d, u, params["write"], base.move(v, u)),
            "negate": change(v, -g),
        }
        for k, m in alt.items():
            out[k] = base.run(data, core, d, m)[0]
        out["same_read"] = self.predict(
            "post_only", data, core, d, u, x, params["write"]
        )
        shared = base.shifted(x, d, self.weight(d, u, params))
        base.agree(out["same_read"], shared)
        return out, alt


def study(seeds):
    return base.study(seeds, Rule())


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
