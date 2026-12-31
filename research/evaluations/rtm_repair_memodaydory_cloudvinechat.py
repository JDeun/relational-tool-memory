"""Move a conditional wiring distribution once after an extra observation."""

import json
from itertools import product

import rtm_repair_memodaydory_mossbeachibis as scalar
import rtm_repair_memodaydory_pinemoorhawk as trial
import torch
from rtm_repair_memodaydory_citrusbaytern import (
    agree,
    at_check,
    blocks,
    error,
    join_mass,
)
from rtm_repair_memodaydory_pinemoorhawk import previous_c as old

SEEDS = range(362301001, 362301009)


def shift(r, g, dense=False):
    if dense:
        first, second = r.unsqueeze(4), r.unsqueeze(3)
        change = (first * second * (first - second)).sum(4)
    else:
        change = r * (r - r.square().sum(3, keepdim=True))
    return r + g[:, None, :, None, :] * change


def raw(d, g, dense=False):
    return dict(d, right=shift(d["right"], g, dense))


def endpoint(data, d, v, g, dense=False):
    local = raw(d, g, dense)
    left, right = join_mass(local, v, dense)
    obs = at_check(data[3], d, 1)
    return left.sum(1).unsqueeze(2) * right * obs


def law(data, d, v):
    table = at_check(data[5], d, 1)
    mask = at_check(data[4], d, 1)
    q = v.new_zeros((len(v), 2, 2))
    assert torch.equal(raw(d, q)["right"], d["right"])
    basis = torch.eye(4, dtype=v.dtype).reshape(1, 4, 2, 1, 2)
    endpoints = []
    errs = []
    for direction in (-1, 1):
        g = q + direction
        r = raw(d, g)["right"]
        assert r.min() >= -1.0e-14 and (r.sum(3) - 1.0).abs().max() < 1.0e-10
        errs.append(error(r, raw(d, g, True)["right"]))
        table4 = endpoint(data, d, v, g)[:, None] * basis
        answer = blocks.base.answers(
            table4.flatten(0, 1),
            mask.repeat_interleave(4, 0),
            table.repeat_interleave(4, 0),
        ).reshape(len(v), 4, 4)
        assert answer.min() >= -1.0e-14
        endpoints.append(answer)
    for bits in product((0, 1), repeat=4):
        weight = v.new_tensor(bits)[None]
        arr = torch.where(weight.bool()[:, :, None], endpoints[1], endpoints[0]).sum(1)
        g = 2 * weight.reshape(1, 2, 2).expand(len(v), 2, 2) - 1
        full = blocks.base.answers(endpoint(data, d, v, g, True), mask, table)
        errs.append(error(arr, full))
        assert arr.sum(1).min() > 0
    assert max(errs) < 1.0e-10
    return torch.stack(endpoints, 1).tolist(), errs


class Design(old.Design):
    def apply(self, d, u, param, v=None, sign=1, blind=False, dense=False):
        if v is None:
            v = d["features"][:, 10]
        if blind:
            u = v = torch.full_like(v, 0.5)
        f = scalar.inputs(d, u, v)
        if blind:
            f[:, 8:13] = 0.5
        g = sign * blocks.residual(f, param).reshape(-1, 2, 2).tanh()
        return raw(d, g, dense), v

    def predict(self, kind, data, core, d, u, x, param):
        if kind == "prev":
            return old.Design().predict("write", data, core, d, u, x, param)
        return super().predict(kind, data, core, d, u, x, param)

    def fit(self, first, n, core, coef):
        data, d, u, x, y = scalar.train_batch(first, n, coef, core)
        mask = scalar.later(d)
        params, records = {}, {}
        for tag in ("write", "separate", "old_b", "masked_fit", "post_only", "prev"):

            def obj(w, kind=tag):
                val = self.predict(kind, data, core, d, u, x, w)
                return blocks.cost(val, y)[mask].mean()

            params[tag], records[tag] = blocks.fit(blocks.init(60), obj)
        return params, records, d["when"]

    def controls(self, data, core, d, u, params, x):
        out, signals = super().controls(data, core, d, u, params, x)
        # Stash the public boundary for analysis after predictions and grading.
        self.diagnostic = data, d
        return out, signals


def study(seeds, design=None):
    if design is None:
        design = Design()
    z = trial.study(seeds, design)
    data, d = design.diagnostic
    v = d["features"][:, 10]
    endpoints, errors = law(data, d, v)
    original = torch.tensor(endpoints, dtype=v.dtype).mean(1).sum(1)
    source = at_check(torch.tensor(z["predictions"]["keep"], dtype=v.dtype), d, 1)
    errors.append(agree(original / original.sum(1, keepdim=True), source))
    z["endpoints"] = endpoints
    z["errors"].extend(errors)
    return z


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
