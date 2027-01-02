"""Test a memory write aligned with the sensitivity of the actual neural reader."""

import json

import rtm_repair_memodaydory_tealplainhawk as b
import torch

SEEDS = range(368501001, 368501009)


def normalize(x):
    return x / (x.square().sum(-1, keepdim=True).sqrt() + 0.05)


def axes(x, net, h):
    pre = x[..., :8] @ net[:64].reshape(2, 8, 4)[h]
    projected = b.direction(x) @ net[64:].reshape(4, 4).T
    return pre, projected, (1 - pre.tanh().square()) * projected


def slope_check(pre, proj, a):
    unit = normalize(a)
    eps = 1.0e-5
    base = (proj * pre.tanh()).sum(-1)

    def response(t):
        return (proj * (pre + t * unit).tanh()).sum(-1)

    assert (response(1.0) >= base - 1.0e-12).all() and (
        response(-1.0) <= base + 1.0e-12
    ).all()
    observed = (response(eps) - response(-eps)) / (2 * eps)
    slope = (unit * a).sum(-1)
    diff = float((observed - slope).abs().max())
    assert diff < 1.0e-7 and slope.min() >= 0
    return diff


class Aligned(b.Reader):
    name = "aligned"
    modes = b.Reader.modes + (
        "old_fit",
        "scaled_fit",
        "gradient_fit",
        "scaled_output_fit",
    )

    def axis(self, x, key):
        if key in ("old_fit", "old_same"):
            return b.direction(x)
        if key in ("scaled_fit", "scaled_output_fit"):
            return normalize(b.direction(x))
        a = axes(x, self.net, self.h)[2]
        if key == "gradient_fit":
            return a
        if key == "negative_axis":
            return -normalize(a)
        return normalize(a)

    def apply(self, x, w, m, key="memory"):
        if key == "scaled_output_fit":
            extra = self.axis(x, key) * b.signal(x, w, m).tanh()[..., None]
            return b.blocks.expert(x, self.net, self.h, extra, "output")
        return super().apply(x, w, m, key)

    def bounds(self, x, w, key, pred, errors):
        m, s, z = b.linear_read(x, w)
        q, _, _, _ = b.coefficients(x, w)
        edge, mean = b.read_limits(q, b.before(s), b.before(z))
        global_edge = torch.stack([-torch.ones_like(m), torch.ones_like(m)], -1)
        axis = self.axis(x, key)
        p = self.apply(x, w, m, key)
        errors.append(b.agree(p, pred[key]))
        uniform = self.apply(x, w, mean, key)
        if key == "old_fit":
            pred["old_uniform"] = uniform
            pred["old_disabled"] = self.apply(x, w, torch.zeros_like(m), key)
        else:
            errors.append(b.agree(uniform, pred["uniform"]))
        winner = b.rank(uniform)
        result = {}
        for scope, ends in (("ratio", edge), ("range", global_edge)):
            held = b.fixed_winner(x, self.net, self.h, w, ends, winner, axis)
            assert torch.equal(b.rank(p)[held], winner[held])
            for i, r in enumerate(ends.unbind(-1)):
                label = key + "_" + scope + "_" + str(i)
                endpoint = self.apply(x, w, r, key)
                assert torch.equal(b.rank(endpoint)[held], winner[held])
                if scope == "ratio" and key == "memory":
                    errors.append(b.agree(endpoint, pred["edge_" + str(i)]))
                else:
                    pred[label] = endpoint
            result[scope] = held.tolist()
        return result

    def score(self, data, core, parts, x, pred, errors):
        values = super().score(data, core, parts, x, pred, errors)
        for key in ("negative_axis", "old_same"):
            pred[key] = self.apply(x, self.w, values[1], key)
        self.details["slope_error"] = slope_check(*axes(x, self.net, self.h))
        # The scalar gain may have either sign. The derivative only fixes the axis.
        pre, proj, a = axes(x, self.net, self.h)
        gain = b.signal(x, self.w, values[1]).tanh()
        effect = (
            proj * ((pre + gain[..., None] * normalize(a)).tanh() - pre.tanh())
        ).sum(-1)
        assert (effect * gain >= -1.0e-12).all()
        self.details["bounds"] = {
            k: self.bounds(x, self.weights[k], k, pred, errors)
            for k in ("old_fit", "memory")
        }
        self.details["old_axis"] = self.axis(x, "old_fit").tolist()
        w = self.weights["mix_fit"]
        m, s, z = b.linear_read(x, w)
        mean = b.read_limits(b.coefficients(x, w)[0], b.before(s), b.before(z))[1]
        pred["mix_off"] = self.apply(x, w, torch.zeros_like(m), "mix_fit")
        pred["mix_uniform"] = self.apply(x, w, mean, "mix_fit")
        return values


def study(seeds):
    return b.prior.study(seeds, Aligned())


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
