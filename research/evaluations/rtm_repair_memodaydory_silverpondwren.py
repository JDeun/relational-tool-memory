"""Anchor recurrent changes to the public reliability mixture and isolate interactions."""

import json

import rtm_repair_memodaydory_hazelriverdove as verified
import torch
from rtm_repair_memodaydory_wildmeadowauk import agree, blocks, mix, previous

SEEDS = range(370501001, 370501009)


def logits(x, net, index):
    panel, out = blocks.split(net)
    u = x[..., :8] @ panel[index]
    return u.tanh() @ out


class Centered(verified.Verified):
    name = "centered_feedback"

    def base(self, x):
        p = mix(x, x[..., 10]).clamp_min(1.0e-12)
        return p * (-logits(x, self.net, self.index)).exp()

    def fit(self, first, n, coef, core, params, fixed):
        x, _, y, _ = self.batch
        log = super().fit(first, n, coef, core, params, fixed)
        self.prev = verified.Verified()
        self.prev.net, self.prev.index = self.net, self.index
        self.old, log["training"]["previous_fit"] = blocks.fit(
            blocks.init(60), lambda w: blocks.cost(self.prev.predict(x, w)[0], y).mean()
        )
        log["weights"]["previous_fit"] = self.old.tolist()
        return log

    def isolate(self, x, r, w):
        panel, out = blocks.split(self.net)
        u = x[..., :8] @ panel[self.index]
        hidden = (u + previous(r)).tanh()
        p = mix(x, x[..., 10]).clamp_min(1.0e-12)
        fixed = (p.log() + (hidden - u.tanh()) @ out).softmax(-1)
        reduced = torch.cat((torch.zeros_like(w[:56]), w[56:]))
        return (
            fixed,
            self.predict(x, reduced)[0],
            self.predict(x, reduced, "disabled")[0],
        )

    def score(self, data, core, parts, x, pred, errors):
        actual = super().score(data, core, parts, x, pred, errors)
        pred["previous_fit"] = self.prev.predict(x, self.old)[0]
        pred["no_center"] = self.prev.predict(x, self.w)[0]
        pred["state_read"], pred["state_replay"], pred["neither"] = self.isolate(
            x, actual[2], self.w
        )
        errors.append(agree(pred["neither"], pred["weighted"]))
        panel, out = blocks.split(self.net)
        u = x[..., :8] @ panel[self.index]
        base = mix(x, x[..., 10]).clamp_min(1.0e-12)
        centered = (base.log() + (actual[1] - u.tanh()) @ out).softmax(-1)
        errors.append(agree(pred["memory"], centered))
        for k in ("state_read", "state_replay"):
            errors.append(agree(pred[k][:, 0], pred["weighted"][:, 0]))
        return actual


def study(seeds):
    return verified.study(seeds, Centered())


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
