"""Shared candidate transforms with a recurrent summary of actual predictions."""

import json
from itertools import permutations

import rtm_repair_memodaydory_hazelriverdove as env
import torch
from rtm_repair_memodaydory_sandyelmauk import agree, blocks, cut, error, mix, rank

SEEDS = range(372101001, 372101009)


def inputs(x):
    a, b = x[..., :4], x[..., 4:8]
    q = mix(x, x[..., 10]).clamp_min(1.0e-12)
    common = x[..., None, 8:].expand(*q.shape, 6)
    f = torch.cat(
        (
            torch.stack((a, b, (a - b).square()), -1),
            common,
            torch.ones_like(a)[..., None],
        ),
        -1,
    )
    e = (x[..., 11] - x[..., 12]) / (x[..., 11] + x[..., 12])
    return f, q, e


def unpack(v):
    g, b, c, d, w = v[40:].chunk(5)
    return v[:40].view(10, 4), g.sigmoid(), b, c, d, w


def short_path(x, v):
    f, p, _ = inputs(x)
    h = (torch.cat((f, p[..., None]), -1) @ v[:55].view(11, 5)).tanh()
    return (p.log() + h @ v[55:]).softmax(-1)


def lag(s):
    return torch.cat((torch.zeros_like(s[:, :1]), s[:, :-1]), 1)


def mixture(x, scores):
    # A common shift to all candidates cancels in this contrast.
    q = torch.logit(x[..., 10], eps=1.0e-12)
    return mix(x, (q + (scores * (x[..., :4] - x[..., 4:8])).sum(-1)).sigmoid())


def caps(e, v):
    _, rate, b, c, _, _ = unpack(v)
    prev = e.new_zeros(len(e), 4)
    limits = []
    for strength in e.unbind(1):
        limits.append(prev)
        prev = (
            rate * prev
            + (1 - rate) * strength.abs()[:, None] * (b.abs() + c.abs()).tanh()
        )
    return torch.stack(limits, 1)


def margins(p, u, v, winner, radius):
    # Exact minimum of each logit gap on the independent coordinate box.
    _, _, _, _, d, w = unpack(v)
    limit = d.abs() * radius[..., None, :]
    a = u.gather(2, winner[..., None, None].expand(*winner.shape, 1, 4))
    center = torch.maximum(-limit, torch.minimum(limit, -(a + u) * 0.5))
    delta = torch.stack(
        [w * ((a + s).tanh() - (u + s).tanh()) for s in (-limit, limit, center)]
    )
    base = p.log()
    gap = base.gather(-1, winner[..., None]) - base + delta.amin(0).sum(-1)
    return gap.scatter(-1, winner[..., None], torch.inf).amin(-1)


def permutation_check(x, call, ref, errors):
    batch, steps = x.shape[:2]
    table = torch.tensor(list(permutations(range(4))))
    index = (
        torch.arange(24)[:, None, None]
        + torch.arange(batch)[None, :, None]
        + 5 * torch.arange(steps)[None, None, :]
    ) % 24
    order = table[index].reshape(-1, steps, 4)
    source = x.repeat(24, 1, 1)
    other = torch.cat(
        [
            source[..., :4].gather(-1, order),
            source[..., 4:8].gather(-1, order),
            source[..., 8:],
        ],
        -1,
    )
    view = call(other)
    inverse = order.argsort(-1)
    p = view[0].gather(-1, inverse)
    expected = ref[0].repeat(24, 1, 1)

    def tied(q):
        return q >= q.amax(-1, keepdim=True) - 1.0e-12

    assert torch.equal(tied(p), tied(expected))
    errors.extend((agree(p, expected), error(view[1], ref[1].repeat(24, 1, 1))))
    return [error(p, expected), error(view[1], ref[1].repeat(24, 1, 1))]


class Shared:
    name = "shared"
    modes = (
        "memory",
        "passive_fit",
        "off_fit",
        "blind_fit",
        "basic_fit",
        "output_fit",
        "mix_fit",
        "short_fit",
    )

    def encode(self, x, v, key):
        f, p, e = inputs(x)
        A, rate, b, c, d, w = unpack(v)
        return f @ A, p, e, rate, b, c, d, w

    def run(self, x, v, key="memory", omit=-1):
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
        tape = []
        for t in range(x.shape[1]):
            pre = u[:, t]
            shift = (d * r)[:, None, :]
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

    def fit(self, first, n, coef, core, params, fixed):
        x, basic, y, record = self.batch
        self.params = {}
        journal = {}
        for key in self.modes:

            def loss(v, k=key):
                prediction = (
                    short_path(x, v)
                    if k == "short_fit"
                    else self.run(basic if k == "basic_fit" else x, v, k)[0]
                )
                return blocks.cost(prediction, y).mean()

            self.params[key], journal[key] = blocks.fit(blocks.init(60), loss)
        self.w = self.params["memory"]
        del self.batch
        return {
            "plan": self.name,
            "training": journal,
            "weights": {k: v.tolist() for k, v in self.params.items()},
            "witness": record,
        }

    def external_strength(self, row):
        return (row[:, 11] - row[:, 12]) / (row[:, 11] + row[:, 12])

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
                h = (u + d * r).tanh()
                columns.append(h)
                masses.append(p.clamp_min(1.0e-12) * (h * w).sum(-1).exp())
            raw = torch.stack(masses, 1)
            y = raw / raw.sum(1, keepdim=True)
            z = sum(h * y[:, j, None] for j, h in enumerate(columns))
            e = self.external_strength(row)
            r = r + (1 - rate) * (e[:, None] * torch.tanh(z * b + c) - r)
            tape.append((y, r, z))
        return tuple(torch.stack(s, 1) for s in zip(*tape, strict=True))

    def verify(self, data, core, parts, x, errors):
        actual = self.run(x, self.w)
        dense = self.direct(x)
        errors.extend(
            [
                agree(actual[0], dense[0]),
                error(actual[1], dense[1]),
                error(actual[2], dense[2]),
            ]
        )
        for n in range(1, 21):
            short = cut(data, torch.arange(len(x)), n)
            prefix = blocks.stream(short, core, parts, n)[0]
            check = self.run(prefix, self.w)
            errors.append(agree(check[0], actual[0][:, :n]))
            errors.extend(
                error(a, b[:, :n]) for a, b in zip(check[1:], actual[1:], strict=True)
            )
        return actual, dense[0]

    def tests(self, x, actual, pred, errors):
        y, r, _z, _ = actual
        v = self.w
        u, p, e, _rate, _b, _c, d, w = self.encode(x, v, "memory")
        radius = caps(e, v)
        assert (lag(r).abs() <= radius + 1.0e-12).all()
        choice = rank(y)
        full = margins(p, u, v, choice, torch.ones_like(radius)) > 1.0e-10
        certain = margins(p, u, v, choice, radius) > 1.0e-10
        assert (certain | ~full).all()
        h = u.tanh()
        lifted = h + (1 - h.square()) * (d * lag(r))[..., None, :]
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
        return {
            "x": x.tolist(),
            "state": r.tolist(),
            "full": full.tolist(),
            "certain": certain.tolist(),
            "omitted": torch.stack(omitted, 1).tolist(),
        }

    def score(self, data, core, parts, x, pred, errors):
        actual, pred["external"] = self.verify(data, core, parts, x, errors)
        pred["memory"] = actual[0]
        for k in self.modes[1:]:
            v = self.params[k]
            pred[k] = short_path(x, v) if k == "short_fit" else self.run(x, v, k)[0]
        for k in ("disabled", "passive", "reverse", "always"):
            pred[k] = self.run(x, self.w, k)[0]
        errors.extend(
            [
                agree(actual[0][:, :2], pred["passive"][:, :2]),
                agree(actual[0][:, 0], pred["disabled"][:, 0]),
            ]
        )
        uniform = torch.full_like(parts[0], 1 / parts[0][0].numel())
        neutral = blocks.stream(
            data, core, (uniform, uniform, torch.zeros_like(parts[2]))
        )[0]
        pred["unlinked"] = self.run(neutral, self.w)[0]
        self.details = self.tests(x, actual, pred, errors)
        self.details["permutation"] = permutation_check(
            x, lambda a: self.run(a, self.w), actual, errors
        )
        return actual

    def repair(self, data, core, parts, pred, errors):
        x = blocks.stream(data, core, parts)[0]
        actual, ref = self.verify(data, core, parts, x, errors)
        pred["repair_memory"] = actual[0]
        errors.append(agree(actual[0], ref))
        self.details["repair_permutation"] = permutation_check(
            x, lambda a: self.run(a, self.w), actual, errors
        )
        return actual

    def replay(self, data, core, parts):
        return self.run(blocks.stream(data, core, parts)[0], self.w)


def study(seeds):
    return env.study(seeds, Shared())


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
