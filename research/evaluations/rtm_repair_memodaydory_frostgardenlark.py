"""Attribute a change to one of two neighbors, measuring writes and reads independently."""

import json

import rtm_repair_memodaydory_mintrockauk as repeated
import rtm_repair_memodaydory_tidebirchowl as once
import torch
from rtm_repair_memodaydory_citrusbaytern import agree, base, join_mass, norm, state

SEEDS = range(364501001, 364501009)


def three(r, obs, p, g, dense=False, pooled=False):
    # Use the same two permutations and coefficients for both transition rules.
    if dense:
        eye = torch.eye(10, dtype=r.dtype)
        minus, plus = [eye[base.GROUP[i]] @ r for i in (1, 2)]
    else:
        minus, plus = [r[:, :, base.GROUP[i], :] for i in (1, 2)]
    atoms = [r * obs, minus * obs, plus * obs]
    a, b, c = [x.sum(2, keepdim=True) for x in atoms]
    z = (1 - p) * a + 0.5 * p * (b + c)

    def ratio(x):
        return (g * (x - a) / (x + a).clamp_min(1.0e-100)).exp()

    if pooled:
        h = k = ratio((b + c) * 0.5)
    else:
        h, k = ratio(b), ratio(c)
    if dense:
        weights = [(1 - p) * a, 0.5 * p * b * h, 0.5 * p * c * k]
        denom = sum(weights).clamp_min(1.0e-100)
        ans = z * sum(
            (w / denom) * norm(atom, 2) for w, atom in zip(weights, atoms, strict=True)
        )
    else:
        ans = z * norm(
            (1 - p) * atoms[0] + (0.5 * p) * (h * atoms[1] + k * atoms[2]), 2
        )
    assert (ans.sum(2, keepdim=True) - z).abs().max() < 1.0e-10
    return ans


def writes_only(rule, data, core, d, spec):
    # At each step read the ordinary predictive state, then store the corrected one.
    v, p, g = spec
    l, r = join_mass(d, v)
    stop = d["stop"]
    out = d["prob"].clone()
    for t in range(3, 20):
        idx = torch.where(stop < t)[0]
        if not len(idx):
            continue
        fresh = (stop[idx] == t - 1)[:, None, None, None]
        prior = torch.where(fresh, p[idx], p.new_full((), 0.1))
        obs = data[3][idx, t]
        plain = (1 - prior) * r[idx] + prior * state.neighbor(r[idx])
        joint = l[idx].sum(1)[:, :, None, :] * plain * obs
        total = joint.sum((1, 2, 3))
        out[idx, t] = base.answers(
            joint / total[:, None, None, None], data[4][idx, t], data[5][idx, t]
        )
        raw = rule.packet(r[idx], obs, prior, g[idx])
        left, right, mass, _ = repeated.advance(data, t, idx, core, l[idx], raw, False)
        assert (mass - total).abs().max() < 1.0e-10
        l = l.index_copy(0, idx, left)
        r = r.index_copy(0, idx, right)
    return out


class Pooled(repeated.Rule):
    def packet(self, r, obs, p, g, dense=False):
        return three(r, obs, p, g, dense, True)


class Rule(repeated.Rule):
    tags = repeated.Rule.tags + ("recurring", "write_fit")

    def packet(self, r, obs, p, g, dense=False):
        return three(r, obs, p, g, dense)

    def predict(self, kind, data, core, d, u, x, param):
        if kind == "recurring":
            return Pooled().predict("write", data, core, d, u, x, param)
        if kind == "write_fit":
            return writes_only(self, data, core, d, self.coefficients(d, u, param))
        return super().predict(kind, data, core, d, u, x, param)

    def controls(self, data, core, d, u, params, x):
        out, alt = super().controls(data, core, d, u, params, x)
        spec = self.coefficients(d, u, params["write"])
        out["once"] = once.roll(self, data, core, d, spec)[0]
        out["memory_only"] = writes_only(self, data, core, d, spec)
        out["pooled"] = repeated.roll(Pooled(), data, core, d, spec)[0]
        assert (
            agree(out["pooled"], repeated.roll(repeated.Rule(), data, core, d, spec)[0])
            < 1.0e-10
        )
        return out, alt


def study(seeds):
    return repeated.study(seeds, Rule())


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
