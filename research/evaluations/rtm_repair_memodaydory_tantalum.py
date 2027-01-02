"""TANTALUM. Learn a transient write from paired drift evidence and current reports."""

import json

import rtm_repair_memodaydory_bromine as br
import rtm_repair_memodaydory_terbium as tb
import torch

DT = tb.DT
SEEDS = (1734401, 1734402, 1734403)
BATCH = 256
N = 65536
DIMS = {
    "site0": 51,
    "site2": 51,
    "site4": 51,
    "linear": 32,
    "nonlinear": 105,
    "output": 105,
}
Q = torch.eye(4, dtype=DT)
MASK = Q[[0, 0, 1, 1, 2, 2, 3]].T


def writes(x, w):
    if x.ndim != 2 or x.shape[1] != 7:
        raise ValueError("seven evidence terms required")
    return (x[:, None, :] * MASK) @ w[:42].view(7, 6)


def head(h, w):
    return (h @ w[-9:-1] + w[-1]).tanh()


def encode(seed):
    stack = tb.t.make(seed)
    frames = {f"site{i}": tb.frame(stack, i) for i in tb.t.SITES}
    frames["base"] = tb.t.baseline(stack)
    return frames


def predict(frames, key, x, w, mode="literal"):
    if key.startswith("site"):
        h = tb.predict(frames[key], writes(x, w), mode)
        return head(h, w)
    if key == "linear":
        return (x @ w[:28].view(7, 4) + w[28:]).tanh()
    if key not in ("nonlinear", "output"):
        raise ValueError("unknown readout")
    features = torch.cat([x[:, None].expand(-1, 4, -1), Q.expand(len(x), -1, -1)], -1)
    h = (features @ w[:88].reshape(11, 8) + w[88:96]).tanh()
    if key == "output":
        h = h + frames["base"]
    return head(h, w)


def initialize(seed, key):
    return 0.15 * torch.randn(
        DIMS[key], generator=torch.Generator().manual_seed(seed * 19 + 3), dtype=DT
    )


def fit(seed):
    frames = encode(seed)
    obs, target, _ = br.generate(seed, N, 3, 5)
    x = br.features(obs, 3, 5)
    result = {}
    for key in DIMS:
        w = initialize(seed, key).requires_grad_()
        opt = torch.optim.Adam([w], lr=0.03, foreach=False)
        errors = []
        for i in range(0, N, BATCH):
            opt.zero_grad(set_to_none=True)
            z = predict(frames, key, x[i : i + BATCH], w)
            loss = (z - target[i : i + BATCH]).square().mean()
            loss.backward()
            opt.step()
            errors.append(loss.detach())
        if not torch.isfinite(w).all():
            raise ArithmeticError("fit failure")
        result[key] = {
            "weights": w.detach().tolist(),
            "mse_by_quarter": torch.stack(errors).view(4, -1).mean(1).tolist(),
        }
    return {"seed": seed, "n": N, "models": result}


if __name__ == "__main__":
    tb.t.setup()
    print(json.dumps([fit(s) for s in SEEDS], sort_keys=True, allow_nan=False))
