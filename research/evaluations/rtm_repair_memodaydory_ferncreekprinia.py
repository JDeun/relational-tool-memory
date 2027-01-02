"""Use local agreement with the two competing hypotheses to route a shared state."""

import json

import torch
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

SEEDS = range(372301001, 372301009)


def sign(x):
    delta = x[..., :4] - x[..., 4:8]
    return torch.where(delta.abs() > 1.0e-12, delta.sign(), 0.0)


def margins(p, u, v, winner, radius, direction):
    # In the same direction the turning point is minus the common midpoint.
    # Opposite and zero signs leave a monotone or constant gap.
    _, _, _, _, d, w = unpack(v)
    width = (1 + d).abs() * radius[..., None, :]
    a = u.gather(2, winner[..., None, None].expand(*winner.shape, 1, 4))
    start = direction.gather(-1, winner[..., None])[..., None]
    other = direction[..., None]
    center = torch.maximum(-width, torch.minimum(width, -0.5 * (a + u) * start))
    values = torch.stack(
        [
            w * ((a + start * s).tanh() - (u + other * s).tanh())
            for s in (-width, width, center)
        ]
    )
    base = p.log()
    gap = base.gather(-1, winner[..., None]) - base + values.amin(0).sum(-1)
    return gap.scatter(-1, winner[..., None], torch.inf).amin(-1)


class Directed(Shared):
    name = "directed"
    modes = Shared.modes + ("previous_fit", "direction_fit", "unit_fit")

    def run(self, x, v, key="memory", omit=-1):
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
        orientation = sign(x) if key != "unit_fit" else torch.ones_like(p)
        if key != "direction_fit":
            d = 1 + d
        tape = []
        for t in range(x.shape[1]):
            pre = u[:, t]
            shift = orientation[:, t, :, None] * (d * r)[:, None, :]
            h = (pre + shift).tanh()
            if key == "output_fit":
                h = pre.tanh()
                logits = (h + (1 - h.square()) * shift) @ w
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
                h = (u + gate[:, None] * (1 + d) * r).tanh()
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
        full = margins(p, u, v, choice, torch.ones_like(radius), direction) > 1.0e-10
        certain = margins(p, u, v, choice, radius, direction) > 1.0e-10
        assert (certain | ~full).all()
        h = u.tanh()
        lifted = (
            h
            + (1 - h.square()) * direction[..., None] * ((1 + d) * lag(r))[..., None, :]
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
        for k in ("previous", "direction", "unit"):
            pred[k + "_same"] = self.run(x, self.w, k + "_fit")[0]
            errors.append(agree(actual[0][:, 0], pred[k + "_same"][:, 0]))
        return actual


def study(seeds):
    return env.study(seeds, Directed())


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
