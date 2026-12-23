"""R8969. Fit a sign-equivariant cohort module and its personal-only counterpart."""

import numpy as np
import rtm_repair_memodaycohort_data as data
import torch
from rtm_repair_memodaycohort_layer import Memory, make_state
from torch.nn import functional as F


def features(bench, t=3):
    h = bench["history"].reshape(-1, 8, 8, 2, 3)
    c = bench["changed"].reshape(-1, 8, 8)
    return make_state(h, c, bench["actions"][..., :t], bench["observed"][..., :t, :])


def fit(x, y, mode, *, epochs=40, batch=256, seed=896804, shuffle=896805):
    if (
        mode not in ("full", "off")
        or x.shape != (len(y), 8, 5)
        or y.shape != (len(x), 8)
    ):
        raise ValueError("Expected groups of eight labeled policies")
    rng = np.random.default_rng(shuffle)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = Memory()
        optimizer = torch.optim.AdamW(
            net.parameters(), lr=0.003, weight_decay=0.01, foreach=False
        )
        losses = []
        for _ in range(epochs):
            total = 0.0
            for idx in torch.as_tensor(rng.permutation(len(x))).split(batch):
                optimizer.zero_grad(set_to_none=True)
                loss = F.binary_cross_entropy_with_logits(net(x[idx], mode), y[idx])
                loss.backward()
                optimizer.step()
                total += float(loss.detach()) * len(idx)
            losses.append(total / len(x))
    result = {
        mode + "_" + k: v.detach().numpy().copy() for k, v in net.state_dict().items()
    }
    return result | {mode + "_loss": np.array(losses)}


def restore(weights, mode, device="cpu"):
    net = Memory()
    net.load_state_dict(
        {k: torch.as_tensor(weights[mode + "_" + k]) for k in net.state_dict()},
        strict=True,
    )
    return net.eval().requires_grad_(False).to(device)


def report():
    bench = data.read(8968)
    x = torch.from_numpy(features(bench).reshape(-1, 8, 5))
    y = torch.as_tensor(bench["y"].reshape(-1, 8), dtype=torch.float32)
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        result = fit(x, y, "full") | fit(x, y, "off")
    finally:
        torch.set_num_threads(threads)
    return {
        "run": 8969,
        "registration": data.REG,
        "sources": [data.PINS[8968]],
        "seeds": [896804, 896805],
        "layout": "Full and independently trained personal-only state_dict arrays. One CPU thread, 40 epochs, AdamW with fixed batch order, 256 groups each. Loss is epoch mean BCE.",
    }, result


if __name__ == "__main__":
    data.io.save(data.file(8969, "fit"), *report())
