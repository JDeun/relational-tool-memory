"""One-way, reversible writes conditioned on observed tests of the peer."""

import numpy as np

EMPTY = (-1, 0)


def training(counts):
    """Learn the receiving state from past records and one current peer event."""
    keys = []
    target = []
    messages = [EMPTY] + [(i, sign) for i in range(7) for sign in (-1, 1)]
    for old, mass in counts.items():
        for receiver in range(2):
            own, peer = divmod(old, 8)[:: 1 - 2 * receiver]
            table = np.asarray(mass).reshape(8, 8)
            if receiver:
                table = table.T
            for k, sign in messages:
                mask = (
                    np.ones(8, dtype=bool)
                    if sign == 0
                    else ((np.arange(8) == k) == (sign == 1))
                )
                y = table[:, mask].sum(1)
                assert y.min() > 0
                target.append(np.log(y / y.sum()))
                keys.append((own, peer, k, sign))
    return keys, np.stack(target)


def design(keys):
    x = np.zeros((len(keys), 23))
    for row, (own, peer, k, sign) in zip(x, keys, strict=True):
        row[own] = 1
        row[8 + peer] = 1
        if k != -1:
            row[16 + k] = sign
    return x


class Ridge:
    def __init__(self, x, y):
        self.center = x.mean(0)
        z = x - self.center
        self.scale = np.sqrt(np.square(z).sum() / len(z))
        z = z / self.scale
        self.bias = y.mean(0)
        d = y - self.bias
        if z.shape[1] < len(z):
            self.coef = np.linalg.solve(z.T @ z + 0.01 * np.eye(z.shape[1]), z.T @ d)
        else:
            self.coef = z.T @ np.linalg.solve(z @ z.T + 0.01 * np.eye(len(z)), d)

    def __call__(self, x):
        return (x - self.center) / self.scale @ self.coef + self.bias


class Encoder:
    def __init__(self, tag):
        import rtm_qwen3_stream as stream
        import torch

        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        config, _, tensors = stream.load(tag)
        layer = stream.block(config, tensors, 0)
        self.basis = stream.weight(tensors["token_embd.weight"], np.arange(32, 56))
        self.norm = layer.post_attention_layernorm
        self.ff = layer.mlp
        self.eps = config.rms_norm_eps
        self.meta = {"width": config.hidden_size, "hash": stream.DIGEST[tag]}

    def encode(self, keys, mode):
        import torch
        import torch.nn.functional as F

        x = design(keys)
        values = []
        with torch.inference_mode():
            for start in range(0, len(x), 64):
                a = torch.tensor(x[start : start + 64], dtype=torch.float32)
                old = self.basis[0] + a[:, :16] @ self.basis[1:17]
                message = a[:, 16:] @ self.basis[17:]
                state = old if mode == "late" else old + message
                if mode == "external":
                    y = (
                        state
                        * torch.rsqrt((state * state).mean(-1, keepdim=True) + self.eps)
                        * self.norm.weight
                    )
                    v = F.silu(F.linear(y, self.ff.gate_proj.weight)) * F.linear(
                        y, self.ff.up_proj.weight
                    )
                    out = state + F.linear(v, self.ff.down_proj.weight)
                else:
                    out = state + self.ff(self.norm(state))
                if mode == "late":
                    out = out + message
                values.append(out.double().numpy())
        return np.vstack(values)


class Bank:
    """Cache only messages that have been received in this execution."""

    def __init__(self, readout, encoder=None, mode="linear"):
        self.readout = readout
        self.encoder = encoder
        self.mode = mode
        self.cache = {}

    def state(self, key):
        if key not in self.cache:
            own, peer, k, sign = key
            if self.mode == "erase":
                k, sign = EMPTY
            if self.mode == "reverse":
                sign = -sign
            single = [(own, peer, k, sign)]
            x = (
                design(single)
                if self.encoder is None
                else self.encoder.encode(single, self.mode)
            )
            value = x[0].copy()
            value.flags.writeable = False
            self.cache[key] = value
        return self.cache[key]

    def probabilities(self, slot):
        logits = self.readout(slot)
        mass = np.exp(logits - logits.max())
        return mass / mass.sum()


class Memory:
    """A probe addressed to the sender writes only the other slot."""

    def __init__(self, bank, history):
        self.bank = bank
        l, r = divmod(history, 8)
        self.identities = ((l, r), (r, l))
        self.events = {}
        self.slots = [bank.state((*key, *EMPTY)) for key in self.identities]

    def _rebuild(self, source):
        dst = 1 - source
        records = [
            (i % 7, 2 * b - 1) for i, b in self.events.items() if i // 7 == source
        ] or [EMPTY]
        states = [self.bank.state((*self.identities[dst], *v)) for v in records]
        self.slots[dst] = states[0] if len(states) == 1 else np.mean(states, axis=0)

    def put(self, action, reply):
        if action not in range(14) or reply not in (0, 1):
            raise ValueError("invalid evidence")
        self.events[action] = reply
        self._rebuild(action // 7)

    def remove(self, action):
        del self.events[action]
        self._rebuild(action // 7)

    def prior(self):
        p, q = [self.bank.probabilities(x) for x in self.slots]
        return np.outer(p, q).ravel()

    def snapshot(self):
        return np.stack(self.slots)
