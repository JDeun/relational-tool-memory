"""R6274. Learn trust from realized, ordered interventions without hidden labels."""

import numpy as np
import rtm_repair_stream_data as data
import torch
from rtm_prefix_locks import PINS
from torch import nn

io = data.io
DEST = data.file(6274, "train")
LOCK = "4c98476a14e64dc2498d8fa9880c8249b6ffe623"
SEEDS = (627103, 627104)
METHODS = ("recurrent", "logistic", "table", "count", "last", "countLast")


class Trust(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(1, 8, batch_first=True)
        self.out = nn.Linear(8, 1)

    def forward(self, bits):
        states, _ = self.gru((2 * bits.float() - 1).unsqueeze(-1))
        return self.out(states).squeeze(-1)


def fit(x, y, test, seed):
    torch.manual_seed(seed)
    model = Trust()
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    history = []
    for _ in range(16):
        loss = []
        for ids in torch.randperm(len(x)).reshape(-1, 64):
            opt.zero_grad()
            pred = model(x[ids])[:, -1]
            value = nn.functional.binary_cross_entropy_with_logits(pred, y[ids].float())
            if not value.isfinite():
                raise ArithmeticError("Nonfinite loss")
            value.backward()
            opt.step()
            loss.append(value.item())
        history.append(np.mean(loss))
    with torch.no_grad():
        prefix = model(test).sigmoid()
        damage = test.clone()
        damage[:, -1] = 1 - damage[:, -1]
        damaged = model(damage).sigmoid()
        damage[:, -1] = test[:, -1]
        if not torch.equal(model(damage).sigmoid(), prefix) or not torch.equal(
            prefix[:, :-1], damaged[:, :-1]
        ):
            raise ValueError("Noncausal edit or failed restoration")
    return {
        "prefix": prefix.numpy(),
        "damaged": damaged.numpy(),
        "loss": np.array(history),
        **{k: w.numpy() for k, w in model.state_dict().items()},
    }


def design(x):
    return np.column_stack([np.ones(len(x)), 2.0 * x - 1])


def logistic(x, y):
    z = design(x)
    d = np.diag([0.0, *np.ones(6)])
    w = np.zeros(7)
    for _ in range(20):
        p = 1 / (1 + np.exp(-z @ w))
        g = z.T @ (p - y) + d @ w
        h = (z.T * (p * (1 - p))) @ z + d
        w -= np.linalg.solve(h, g)
    return w


def baselines(x, y, test):
    w = logistic(x, y)
    scores = 1 / (1 + np.exp(-design(test) @ w))
    same = np.all(x[:, None] == test[None], axis=-1)
    freq = (1 + same.T @ y.astype(float)) / (same.sum(0) + 2)
    count = (1.0 + test.sum(1)) / 8
    last = test[:, -1]
    tied = np.where(count == 0.5, last, count)
    return w, np.stack([scores, freq, count, last, tied])


def report():
    torch.set_num_threads(1)
    a = io.load(data.DEST, PINS[6271])
    observed = data.recover(a, "learn_")
    x, y = observed[:, :6], observed[:, 6]
    held = data.recover(a, "test_").reshape(3, 64, 6)
    if not np.all(held == held[:1]) or len(np.unique(held[0], axis=0)) != 64:
        raise ValueError("Incorrect history coverage")
    test = held[0]
    results = [fit(*map(torch.from_numpy, (x, y, test)), seed) for seed in SEEDS]
    rows = {k: np.stack([z[k] for z in results]) for k in results[0]}
    w, other = baselines(x, y, test)
    value = np.concatenate(
        [rows["prefix"][:, None, :, -1], np.broadcast_to(other, (2, *other.shape))],
        axis=1,
    )
    return {
        "run": 6274,
        "registration": data.REG,
        "lock": LOCK,
        "sources": [PINS[6271]],
        "seeds": SEEDS,
        "methods": METHODS,
        "layout": "Probabilities by seed, predictor, six observed winners in lexical bit order. Prefix is causal probability after each of the six observations. Stored GRU weights and 16 epoch losses.",
    }, {"test": test, "probability": value, "lag": w, **rows}


if __name__ == "__main__":
    io.save(DEST, *report())
