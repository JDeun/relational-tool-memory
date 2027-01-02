"""Reweight learned coordinates of a residual before its use by the next MLP."""

import json

import rtm_repair_memodaydory_russetdove as c
import torch

b = c.b
EPS = 1 / 64
SEEDS = range(93501001, 93501007)


def transform(x, r, d, inv, dense=False, eps=EPS):
    if dense:
        eye = torch.eye(x.shape[-1], dtype=x.dtype)
        w = eye + eps * (d[None] * r[:, None, :]) @ inv
        return torch.bmm(x[:, None], w)[:, 0]
    return x + (eps * ((x @ d) * r)) @ inv


def recover(y, x, d, eps=EPS):
    den = (x @ d).abs()
    num = ((y - x) @ d) / eps
    return torch.where(den > 1e-12, num / den.clamp_min(1e-12), 0.0).clamp(
        -0.99999999, 0.99999999
    )


class Coordinates(c.Centered):
    main = "coordinate"
    modes = ("coordinate", "axis", "sign")

    def train(self, rng):
        d = self.decoders[0]
        assert torch.linalg.matrix_rank(d) == 4
        raw = torch.eye(8, dtype=d.dtype)[:, :4]
        self.params = {
            "coordinate": ((d, torch.linalg.pinv(d)), d),
            "axis": ((raw, raw.T), raw),
            "sign": ((d, None), None),
        }

    def rel(self, w):
        return super().rel(w) * self.rho

    def signal(self, h):
        return h[:, -1]

    def state(self, h, r, A, mode, external=False):
        x = self.signal(h)
        d, inv = A
        if mode == "sign":
            return (x @ d).sign() * r
        return transform(x, r, d, inv, external)

    def read(self, x, y, B):
        return x if B is None else recover(x, y, B)

    def general_state(self, h, state, neutral):
        return self.base.layer(b.join(h, state), 1)

    def block(self, h, r, A, mode):
        return self.general_state(h, self.state(h, r, A, mode), None), None, None


def study(seeds=SEEDS):
    x = c.study(seeds, Coordinates)
    x["sign_matches"] = all(
        t["actions"]["sign"] == 0 and t["scores"]["sign"] == t["scores"]["coordinate"]
        for s in x["rows"]
        for t in s
    )
    return x


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
