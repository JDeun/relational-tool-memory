"""Read four causal sufficient statistics before a hidden nonlinearity."""

import json

import rtm_repair_memodaydory_sandyelmauk as prior
import torch
from rtm_repair_memodaydory_sandyelmauk import agree, blocks, error, mix, rank


def coefficients(x, w):
    # x contains only the public feature stream from the shared two hypotheses.
    assert x.ndim == 3 and x.shape[-1] == 14 and w.shape == (60,)
    z0, z1 = x[..., 11:13].unbind(-1)
    assert (z0 >= 0).all() and (z1 >= 0).all() and (z0 + z1).min() > 0
    q, k = (
        torch.nn.functional.softplus(x @ w[:28].reshape(14, 2)),
        torch.nn.functional.softplus(x @ w[28:56].reshape(14, 2)),
    )
    return q, k, (z0 - z1) / (z0 + z1), w[56].sigmoid()


def linear_read(x, w, mode="memory"):
    # Output uses state from the prefix ending strictly before the current step.
    q, k, v, decay = coefficients(x, w)
    num = x.new_zeros((len(x), 2))
    den = torch.zeros_like(num)
    if mode == "recent":
        decay = decay * 0
    if mode == "reverse":
        v = -v
    if mode == "disabled":
        v = v * 0
    history = []
    for t in range(x.shape[1]):
        r = (q[:, t] * num).sum(1) / ((q[:, t] * den).sum(1) + 1.0e-12)
        num = num * decay + k[:, t] * v[:, t, None]
        den = den * decay + k[:, t]
        history.append((r, num, den))
    return tuple(torch.stack(col, 1) for col in zip(*history, strict=True))


def history_read(x, w):
    # Direct time expansion. Integer powers including lag zero for current state.
    q, k, v, decay = coefficients(x, w)
    time = torch.arange(x.shape[1])
    lag = time[:, None] - time[None, :]
    past = torch.where(lag > 0, decay ** (lag - 1).clamp_min(0), 0.0)
    through = torch.where(lag >= 0, decay ** lag.clamp_min(0), 0.0)
    weights = (q @ k.transpose(1, 2)) * past[None]
    read = (weights * v[:, None]).sum(-1) / (weights.sum(-1) + 1.0e-12)
    return read, through @ (k * v[..., None]), through @ k


SEEDS = range(368301001, 368301009)


def before(x):
    return torch.cat([torch.zeros_like(x[:, :1]), x[:, :-1]], 1)


def signal(x, w, m):
    return w[57] + w[58] * (2 * x[..., 10] - 1) + w[59] * m


def direction(x):
    return x[..., :4] - x[..., 4:8]


def mean_read(x, w):
    q, k, v, decay = coefficients(x, w)
    weight = (q + k).sum(-1) / 4.0
    num = den = torch.zeros_like(v[:, 0])
    readings = []
    for t in range(x.shape[1]):
        readings.append(num / (den + 1.0e-12))
        num = num * decay + weight[:, t] * v[:, t]
        den = den * decay + weight[:, t]
    return torch.stack(readings, 1)


def read_limits(q, s, z):
    # Change the direction of q but preserve its 1-norm and the exact epsilon term.
    total = q.sum(-1, keepdim=True)
    extreme = total * s / (total * z + 1.0e-12)
    neutral = (total * s.sum(-1, keepdim=True)) / (
        total * z.sum(-1, keepdim=True) + 2.0e-12
    )
    return extreme, neutral.squeeze(-1)


def fixed_winner(x, net, h, w, edge, answer, axis):
    # Works for an expert with a 4-coordinate perturbation before tanh.
    mat = net[:64].reshape(2, 8, 4)[h]
    out = net[64:].reshape(4, 4)
    skip = x[..., 4 * h : 4 * h + 4].clamp_min(1.0e-12).log()
    hidden = []
    for m in edge.unbind(-1):
        hidden.append(
            (x[..., :8] @ mat + axis * signal(x, w, m).tanh()[..., None]).tanh()
        )
    # Difference to each rival is a sum of monotone terms in one scalar.
    delta = out.T[answer][..., None, :] - out.T
    a = skip.gather(-1, answer[..., None]) - skip
    lower = a + torch.minimum(
        hidden[0][..., None, :] * delta, hidden[1][..., None, :] * delta
    ).sum(-1)
    return lower.scatter(-1, answer[..., None], torch.inf).amin(-1) > 1.0e-10


class Reader:
    name = "causal"
    modes = (
        "memory",
        "zero_fit",
        "blind_fit",
        "avg_fit",
        "plain_fit",
        "output_fit",
        "mix_fit",
    )

    def axis(self, x, key):
        return direction(x)

    def apply(self, x, w, m, key="memory"):
        g = signal(x, w, m)
        if key == "mix_fit":
            return mix(x, g.sigmoid())
        value = blocks.gate(x, w) if key == "plain_fit" else g
        extra = self.axis(x, key) * value.tanh()[..., None]
        return blocks.expert(
            x,
            self.net,
            self.h,
            extra,
            "output" if key in ("output_fit", "output_same") else "adapter",
        )

    def evaluate(self, x, w, key):
        if key == "blind_fit":
            x = blocks.masked(x, x.new_full((5,), 0.5))
        if key in ("zero_fit", "plain_fit"):
            m = torch.zeros_like(x[..., 0])
        elif key == "avg_fit":
            m = mean_read(x, w)
        else:
            m = linear_read(x, w, key)[0]
        return self.apply(x, w, m, key)

    def fit(self, first, n, coef, core, params, fixed):
        self.net, self.h = params["blocks"], fixed
        x, y = blocks.train_data(first + 90000, n, core, coef)
        self.weights = {}
        diary = {}
        for mode in self.modes:

            def loss(w, key=mode):
                return blocks.cost(self.evaluate(x, w, key), y).mean()

            self.weights[mode], diary[mode] = blocks.fit(blocks.init(60), loss)
        self.w = self.weights["memory"]
        return {
            "plan": self.name,
            "training": diary,
            "weights": {k: v.tolist() for k, v in self.weights.items()},
        }

    def direct(self, x, read):
        # Evaluate the hidden projection by a separate contraction and normalize explicitly.
        net, h = self.net, self.h
        linear = torch.einsum("bti,ij->btj", x[..., :8], net[:64].reshape(2, 8, 4)[h])
        extra = self.axis(x, "memory") * torch.tanh(signal(x, self.w, read))[..., None]
        logits = torch.einsum(
            "btj,jk->btk", (linear + extra).tanh(), net[64:].reshape(4, 4)
        )
        factor = x[..., 4 * h : 4 * h + 4].clamp_min(1.0e-12) * logits.exp()
        return factor / factor.sum(-1, keepdim=True)

    def sequence(self, x):
        m, s, z = linear_read(x, self.w)
        return self.apply(x, self.w, m), m, s, z, x

    def verify(self, data, core, parts, x, errors):
        actual = self.sequence(x)
        m, s, z = history_read(x, self.w)
        dense = self.direct(x, m)
        errors.extend(
            [
                agree(actual[0], dense),
                error(actual[1], m),
                error(actual[2], s),
                error(actual[3], z),
            ]
        )
        assert (s.abs() <= z + 1.0e-12).all() and m.abs().max() <= 1.0 + 1.0e-12
        for t in range(1, 21):
            short = prior.cut(data, torch.arange(len(x)), t)
            prefix = blocks.stream(short, core, parts, t)[0]
            check = self.sequence(prefix)
            errors.append(agree(check[0], actual[0][:, :t]))
            errors.extend(
                error(u, v[:, :t]) for u, v in zip(check[1:], actual[1:], strict=True)
            )
        return actual, dense

    def score(self, data, core, parts, x, pred, errors):
        w = self.w
        actual, dense = self.verify(data, core, parts, x, errors)
        pred["memory"], m, s, z, _ = actual
        pred["external"] = dense
        for k in self.modes[1:]:
            pred[k] = self.evaluate(x, self.weights[k], k)
        for k in ("recent", "disabled", "reverse", "output_same"):
            pred[k] = self.evaluate(x, w, k)
        errors.extend(
            [
                agree(pred["memory"][:, 0], pred["disabled"][:, 0]),
                agree(pred["reverse"], self.apply(x, w, -m)),
            ]
        )
        uniform = torch.full_like(parts[0], 1.0 / 40)
        neutral, _ = blocks.stream(
            data, core, (uniform, uniform, torch.zeros_like(parts[2]))
        )
        pred["unlinked"] = self.sequence(neutral)[0]
        q, _, _, _ = coefficients(x, w)
        edge, mean = read_limits(q, before(s), before(z))
        assert (m >= edge.amin(-1) - 1.0e-12).all() and (
            m <= edge.amax(-1) + 1.0e-12
        ).all()
        pred["uniform"] = self.apply(x, w, mean)
        winner = rank(pred["uniform"])
        fixed = fixed_winner(
            x, self.net, self.h, w, edge, winner, self.axis(x, "memory")
        )
        for j in range(2):
            pred["edge_" + str(j)] = self.apply(x, w, edge[..., j])
        for k in ("memory", "edge_0", "edge_1"):
            assert torch.equal(winner[fixed], rank(pred[k])[fixed])
        self.details = {
            "x": x.tolist(),
            "read": m.tolist(),
            "num": s.tolist(),
            "den": z.tolist(),
            "edge": edge.tolist(),
            "uniform": mean.tolist(),
            "certified": fixed.tolist(),
            "axis": self.axis(x, "memory").tolist(),
        }
        return actual

    def repair(self, data, core, parts, pred, errors):
        x = blocks.stream(data, core, parts)[0]
        fixed, ref = self.verify(data, core, parts, x, errors)
        pred["repair_memory"] = fixed[0]
        self.details["corrected"] = fixed[1].tolist()
        errors.append(agree(fixed[0], ref))
        return fixed

    def replay(self, data, core, parts):
        return self.sequence(blocks.stream(data, core, parts)[0])


def study(seeds):
    return prior.study(seeds, Reader())


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
