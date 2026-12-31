"""Fade state shifts with the size of the public disagreement."""

import json

import torch
from rtm_repair_memodaydory_ferncreekprinia import Directed, sign
from rtm_repair_memodaydory_mosswillowauk import (
    Shared,
    agree,
    blocks,
    caps,
    env,
    lag,
    mixture,
    rank,
    unpack,
)

SEEDS = range(372501001, 372501009)


def scale(x):
    gap = (x[..., :4] - x[..., 4:8]).abs()
    return gap / (gap + 1 / 16)


def blend(u, shift, factor):
    return u.tanh() + factor * ((u + shift).tanh() - u.tanh())


def margins(p, u, v, winner, radius, direction, alpha):
    _, _, _, _, d, w = unpack(v)
    width = (1 + d).abs() * radius[..., None, :]
    a = u.gather(2, winner[..., None, None].expand(*winner.shape, 1, 4))
    start = direction.gather(-1, winner[..., None])[..., None]
    other = direction[..., None]
    top = alpha.gather(-1, winner[..., None])[..., None]
    rest = alpha[..., None]
    # sqrt(top) cosh(u+t) = sqrt(rest) cosh(a+t) for the equal-sign stationary point.
    num = rest.sqrt() * (-a).exp() - top.sqrt() * (-u).exp()
    den = top.sqrt() * u.exp() - rest.sqrt() * a.exp()
    ok = (num * den > 0) & (start == other) & (start != 0)
    interior = 0.5 * start * torch.where(ok, num, torch.ones_like(num)).abs().log()
    interior -= 0.5 * start * torch.where(ok, den, torch.ones_like(den)).abs().log()
    center = torch.maximum(-width, torch.minimum(width, interior))
    values = torch.stack(
        [
            w * (blend(a, start * s, top) - blend(u, other * s, rest))
            for s in (-width, width, center)
        ]
    )
    base = p.log()
    gap = base.gather(-1, winner[..., None]) - base + values.amin(0).sum(-1)
    return gap.scatter(-1, winner[..., None], torch.inf).amin(-1)


class Attenuated(Shared):
    name = "attenuated"
    modes = Directed.modes + ("old_fit",)

    def run(self, x, v, key="memory", omit=-1):
        if key == "old_fit":
            return Directed().run(x, v, omit=omit)
        if key == "previous_fit":
            return Shared().run(x, v, omit=omit)
        if key == "blind_fit":
            x = blocks.masked(x, x.new_full((5,), 0.5))
        u, p, e, rate, b, c, d, w = self.encode(x, v, key)
        if key in ("disabled", "off_fit"):
            e = torch.zeros_like(e)
        if key == "reverse":
            e = -e
        if key == "always":
            e = torch.ones_like(e)
        r = torch.zeros_like(u[:, 0, 0])
        strength = scale(x)
        orientation = sign(x) if key != "unit_fit" else torch.ones_like(p)
        if key != "direction_fit":
            d = 1 + d
        tape = []
        for t in range(x.shape[1]):
            pre = u[:, t]
            shift = orientation[:, t, :, None] * (d * r)[:, None, :]
            factor = strength[:, t, :, None]
            h = blend(pre, shift, factor)
            if key == "output_fit":
                h = pre.tanh()
                logits = (h + (1 - h.square()) * shift * factor) @ w
            else:
                logits = h @ w
            y = (
                mixture(x[:, t], logits)
                if key == "mix_fit"
                else (p[:, t].log() + logits).softmax(-1)
            )
            read, weight = h, y
            if key in ("passive", "passive_fit"):
                read = pre.tanh()
                weight = (p[:, t].log() + read @ w).softmax(-1)
            z = (weight[..., None] * read).sum(-2)
            update = e[:, t, None] * (b * z + c).tanh()
            r = rate * r + (1 - rate) * update * (t != omit)
            tape.append((y, r, z))
        return (*[torch.stack(items, 1) for items in zip(*tape, strict=True)], x)

    def direct(self, x):
        # Evaluate every candidate separately and normalize products directly.
        v = self.w
        A = v[:40].view(10, 4)
        rate = 1 / (1 + (-v[40:44]).exp())
        b, c, d, w = v[44:].chunk(4)
        r = x.new_zeros(len(x), 4)
        tape = []
        for row in x.unbind(1):
            masses = []
            columns = []
            for k in range(4):
                a, t = row[:, k], row[:, k + 4]
                p = row[:, 10] * a + (1 - row[:, 10]) * t
                f = torch.stack(
                    (a, t, (a - t) ** 2, *row[:, 8:].unbind(1), torch.ones_like(a)), 1
                )
                u = torch.einsum("bi,ij->bj", f, A)
                diff = a - t
                gate = (diff > 1.0e-12).to(r.dtype) - (diff < -1.0e-12).to(r.dtype)
                weight = diff.abs()[:, None]
                h = (
                    weight * (u + gate[:, None] * (1 + d) * r).tanh() + u.tanh() / 16
                ) / (weight + 1 / 16)
                columns.append(h)
                masses.append(p.clamp_min(1.0e-12) * (h * w).sum(-1).exp())
            raw = torch.stack(masses, 1)
            y = raw / raw.sum(1, keepdim=True)
            z = sum(h * y[:, j, None] for j, h in enumerate(columns))
            e = self.external_strength(row)
            r = r + (1 - rate) * (e[:, None] * torch.tanh(z * b + c) - r)
            tape.append((y, r, z))
        return tuple(torch.stack(s, 1) for s in zip(*tape, strict=True))

    def tests(self, x, actual, pred, errors):
        y, r, _z, _ = actual
        v = self.w
        u, p, e, _rate, _b, _c, d, w = self.encode(x, v, "memory")
        radius = caps(e, v)
        assert (lag(r).abs() <= radius + 1.0e-12).all()
        choice = rank(y)
        direction = sign(x)
        alpha = scale(x)
        full = (
            margins(p, u, v, choice, torch.ones_like(radius), direction, alpha)
            > 1.0e-10
        )
        certain = margins(p, u, v, choice, radius, direction, alpha) > 1.0e-10
        assert (certain | ~full).all()
        h = u.tanh()
        lifted = (
            h
            + (1 - h.square())
            * alpha[..., None]
            * direction[..., None]
            * ((1 + d) * lag(r))[..., None, :]
        )
        pred["lift"] = (p.log() + lifted @ w).softmax(-1)
        errors.append(agree(y[:, 0], pred["lift"][:, 0]))
        omitted = []
        for t in range(20):
            alt, state, _, _ = self.run(x, v, omit=t)
            assert torch.equal(alt[:, : t + 1], y[:, : t + 1])
            assert (lag(state).abs() <= radius + 1.0e-12).all()
            changed = rank(alt)
            assert torch.equal(changed[certain], choice[certain])
            omitted.append(changed)
        for key in ("passive", "disabled", "reverse"):
            assert torch.equal(rank(pred[key])[certain], choice[certain])
        assert torch.equal(rank(pred["always"])[full], choice[full])
        return {
            "x": x.tolist(),
            "state": r.tolist(),
            "full": full.tolist(),
            "certain": certain.tolist(),
            "omitted": torch.stack(omitted, 1).tolist(),
        }

    def score(self, data, core, parts, x, pred, errors):
        actual = super().score(data, core, parts, x, pred, errors)
        for k in ("previous", "direction", "unit", "old"):
            pred[k + "_same"] = self.run(x, self.w, k + "_fit")[0]
            errors.append(agree(actual[0][:, 0], pred[k + "_same"][:, 0]))
        return actual


def study(seeds):
    return env.study(seeds, Attenuated())


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
