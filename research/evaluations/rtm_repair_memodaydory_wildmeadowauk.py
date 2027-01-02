"""Feedback through the hidden activation that determined the previous prediction."""

import json

import rtm_repair_memodaydory_sandyelmauk as prior
import torch
from rtm_repair_memodaydory_sandyelmauk import agree, blocks, error, mix, rank

SEEDS = range(370101001, 370101009)


def sequential(z, e, rate, passive=False, omit=-1):
    # z is preactivation including perceptual projection. Every value of e is in [-1,1].
    state = torch.zeros_like(z[:, 0])
    timeline = []
    for t in range(z.shape[1]):
        h = (z[:, t] + state).tanh()
        value = z[:, t].tanh() if passive else h
        if t == omit:
            value = torch.zeros_like(value)
        state = rate * state + (1 - rate) * e[:, t, None] * value
        timeline.append((h, state))
    return tuple(torch.stack(col, 1) for col in zip(*timeline, strict=True))


def passive_direct(z, e, rate):
    # Independent time expansion of writes free of the previous state.
    idx = torch.arange(z.shape[1])
    age = idx[:, None] - idx[None, :]
    matrix = torch.where(age[..., None] >= 0, rate ** age.clamp_min(0)[..., None], 0.0)
    transmitted = (1 - rate) * e[..., None] * z.tanh()
    state = torch.einsum("tnh,bnh->bth", matrix, transmitted)
    prev = torch.cat((torch.zeros_like(state[:, :1]), state[:, :-1]), 1)
    return (z + prev).tanh(), state


def one_step_limits(z, e, rate):
    h, state = sequential(z, e, rate)
    _h0, reference = passive_direct(z, e, rate)
    # A scalar positive/negative disclosure may change feedback, never expand it above unit slope.
    abs_e = e.abs().unsqueeze(-1)
    rho = rate + (1 - rate) * abs_e
    assert (rho <= 1.0).all() and (rho >= 0.0).all()
    E = abs_e.cummax(1).values
    assert (state.abs() <= E + 1.0e-12).all()
    assert (reference.abs() <= E + 1.0e-12).all()
    assert ((state - reference).abs() <= E.square() + 1.0e-12).all()
    # Prior to observing the next readout, bound all 1-write omissions componentwise.
    worst = torch.zeros_like(h[:, 0])
    bound = []
    for t in range(z.shape[1]):
        bound.append(worst)
        innovation = (1 - rate) * abs_e[:, t] * h[:, t].abs()
        worst = torch.maximum(worst * rho[:, t], innovation)
    return torch.stack(bound, 1)


def tight_limit(z, e, rate):
    # Valid when all inputs, observation likelihoods and coefficients are unchanged.
    h, state = sequential(z, e, rate)
    s = torch.zeros_like(h[:, 0])
    b = torch.zeros_like(s)
    uncertainty = []
    for t in range(z.shape[1]):
        x = (z[:, t] + s).abs()
        high = 1.0 - (x - b).clamp_min(0).tanh().square()
        low = 1.0 - (x + b).tanh().square()
        uncertainty.append(high * b)
        strength = (1 - rate) * e[:, t, None]
        derivative = torch.maximum(
            (rate + strength * high).abs(), (rate + strength * low).abs()
        )
        b = torch.maximum(derivative * b, (strength * h[:, t]).abs())
        s = state[:, t]
    return torch.stack(uncertainty, 1)


def stable(logits, weight, limit):
    # h @ weight is the changeable part of the logits. Last dimension has four classes.
    best = logits.argmax(-1, keepdim=True)
    margins = logits.gather(-1, best) - logits
    differences = weight.T[best.squeeze(-1)].unsqueeze(-2) - weight.T
    lower = margins - (differences.abs() * limit[..., None, :]).sum(-1)
    return lower.scatter(-1, best, torch.inf).amin(-1) > 1.0e-10


def prepare(x, net, index, w):
    panels, out = blocks.split(net)
    z = x[..., :8] @ panels[index] + (x @ w[:56].reshape(14, 4)).tanh()
    a, b = x[..., 11], x[..., 12]
    e = (8 * (a - b) / (a + b)).tanh()
    return z, e, w[56:].sigmoid(), out


def previous(r):
    return torch.cat((torch.zeros_like(r[:, :1]), r[:, :-1]), dim=1)


class Feedback:
    modes = ("memory", "passive_fit", "off_fit", "blind_fit", "output_fit", "mix_fit")
    name = "hidden_feedback"

    def training(self, first, n, coef, core):
        return blocks.train_data(first + 90000, n, core, coef)

    def fit(self, first, n, coef, core, params, fixed):
        self.net, self.index = params["blocks"], fixed
        x, y = self.training(first, n, coef, core)
        self.weights = {}
        diary = {}
        for mode in self.modes:

            def loss(w, key=mode):
                return blocks.cost(self.predict(x, w, key)[0], y).mean()

            self.weights[mode], diary[mode] = blocks.fit(blocks.init(60), loss)
        self.w = self.weights["memory"]
        return {
            "plan": self.name,
            "training": diary,
            "weights": {k: v.tolist() for k, v in self.weights.items()},
        }

    def base(self, x):
        h = self.index
        return x[..., 4 * h : 4 * h + 4].clamp_min(1.0e-12)

    def inputs(self, x, w):
        return prepare(x, self.net, self.index, w)

    def predict(self, x, w, key="memory"):
        if key == "blind_fit":
            x = blocks.masked(x, x.new_full((5,), 0.5))
        z, e, rate, out = self.inputs(x, w)
        if key in ("off_fit", "disabled"):
            e = torch.zeros_like(e)
        if key == "reverse":
            e = -e
        if key == "ignore":
            e = torch.ones_like(e)
        h, r = sequential(
            z,
            e,
            rate,
            passive=key in ("passive", "passive_fit", "output_fit", "output_same"),
        )
        if key == "mix_fit":
            # Train the same state to weight the two hypotheses directly.
            q = ((h @ out) * (x[..., :4] - x[..., 4:8])).sum(-1).sigmoid()
            p = mix(x, q)
        else:
            residual = (
                z.tanh() @ out + previous(r)
                if key in ("output_fit", "output_same")
                else h @ out
            )
            p = (self.base(x).log() + residual).softmax(-1)
        return p, h, r, x

    def external(self, x):
        panel = self.net[:64].view(2, 8, 4)[self.index]
        z = torch.einsum("bti,ij->btj", x[..., :8], panel)
        z = z + torch.einsum("bti,ij->btj", x, self.w[:56].view(14, 4)).tanh()
        rate = 1 / (1 + (-self.w[56:]).exp())
        r = torch.zeros_like(z[:, 0])
        states = []
        for u, lik in zip(z.unbind(1), x[..., 11:13].unbind(1), strict=True):
            h = torch.tanh(r + u)
            signed = (lik[:, :1] - lik[:, 1:]) / lik.sum(-1, keepdim=True)
            r = r + (1 - rate) * ((8 * signed).tanh() * h - r)
            states.append((h, r))
        h, r = [torch.stack(seq, 1) for seq in zip(*states, strict=True)]
        extra = torch.einsum("btj,jk->btk", h, self.net[64:].view(4, 4))
        p = self.base(x) * extra.exp()
        return p / p.sum(-1, keepdim=True), h, r

    def verify(self, data, core, parts, x, errors):
        actual = self.predict(x, self.w)
        ext = self.external(x)
        errors.extend(
            (
                agree(actual[0], ext[0]),
                error(actual[1], ext[1]),
                error(actual[2], ext[2]),
            )
        )
        for t in range(1, x.shape[1] + 1):
            short = prior.cut(data, torch.arange(len(x)), t)
            prefix = blocks.stream(short, core, parts, t)[0]
            check = self.predict(prefix, self.w)
            errors.append(agree(check[0], actual[0][:, :t]))
            errors.extend(
                error(a, b[:, :t]) for a, b in zip(check[1:], actual[1:], strict=True)
            )
        return actual, ext[0]

    def score(self, data, core, parts, x, pred, errors):
        actual, pred["external"] = self.verify(data, core, parts, x, errors)
        pred["memory"], h, r, _ = actual
        for key in self.modes[1:]:
            pred[key] = self.predict(x, self.weights[key], key)[0]
        for key in ("disabled", "reverse", "ignore", "passive", "output_same"):
            pred[key] = self.predict(x, self.w, key)[0]
        uniform = torch.full_like(parts[0], 1 / parts[0][0].numel())
        neutral = blocks.stream(
            data, core, (uniform, uniform, torch.zeros_like(parts[2]))
        )[0]
        pred["unlinked"] = self.predict(neutral, self.w)[0]
        z, e, rate, out = self.inputs(x, self.w)
        dense, s = passive_direct(z, e, rate)
        ref = self.predict(x, self.w, "passive")
        errors.extend(
            [
                agree(pred["memory"][:, :2], pred["passive"][:, :2]),
                agree(pred["memory"][:, 0], pred["disabled"][:, 0]),
                error(ref[1], dense),
                error(ref[2], s),
                agree(ref[0], (self.base(x).log() + dense @ out).softmax(-1)),
            ]
        )
        limit = tight_limit(z, e, rate)
        assert (limit <= one_step_limits(z, e, rate) + 1.0e-12).all()
        frozen = stable(self.base(x).log() + h @ out, out, limit)
        win = rank(pred["memory"])
        omitted = []
        for t in range(x.shape[1]):
            alt, state = sequential(z, e, rate, omit=t)
            assert torch.equal(alt[:, : t + 1], h[:, : t + 1])
            assert ((alt - h).abs() <= limit + 1.0e-12).all()
            assert torch.equal(state[:, :t], r[:, :t])
            chosen = rank((self.base(x).log() + alt @ out).softmax(-1))
            assert torch.equal(chosen[frozen], win[frozen])
            omitted.append(chosen)
        self.details = {
            "x": x.tolist(),
            "h": h.tolist(),
            "state": r.tolist(),
            "frozen": frozen.tolist(),
            "limit": limit.tolist(),
            "omitted": torch.stack(omitted, 1).tolist(),
        }
        return actual

    def repair(self, data, core, parts, pred, errors):
        x = blocks.stream(data, core, parts)[0]
        actual, ref = self.verify(data, core, parts, x, errors)
        pred["repair_memory"] = actual[0]
        errors.append(agree(actual[0], ref))
        return actual

    def replay(self, data, core, parts):
        return self.predict(blocks.stream(data, core, parts)[0], self.w)


def study(seeds):
    return prior.study(seeds, Feedback())


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
