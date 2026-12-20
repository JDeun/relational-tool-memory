"""R5772. Learn reliance on completed evidence, then lock predictions before scoring."""

import numpy as np
import rtm_rounding_histories as data
import torch
from rtm_carry_online_budget_confirmation_source_frontier import store_results
from torch import nn

REG = "9e458445970a9f2a6583bca0982cfdc995e04f46"
DEST = data.base.DEST.with_name("rtm-autoresearch-5772-rounding-reliability.json")
SEEDS = (57721, 57722, 57723)
ARMS = (
    "fixed50",
    "fixed90",
    "fixed99",
    "beta4",
    "beta8",
    "beta16",
    "beta32",
    "hmm",
    "relation",
    "plain",
    "off",
    "shuffled",
)
KEYS = (
    "run",
    "registration",
    "seeds",
    "arms",
    "epochs",
    "batch",
    "parameters",
    "lr",
    "development",
)


class Memory(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(9, 8, batch_first=True)
        self.head = nn.Linear(8, 1)
        decay = 0.875 ** torch.arange(31, -1, -1, dtype=torch.float32)
        self.register_buffer("decay", decay / decay.sum())

    def forward(self, x, enabled):
        states, _ = self.gru(x)
        signed = 2 * x[:, :, 8] - 1
        relation = (states * (signed * self.decay)[:, :, None]).sum(1)
        last = states[:, -1]
        read = torch.cat(
            [last[:, :4], last[:, 4:] + float(enabled) * relation[:, 4:]], dim=1
        )
        return self.head(read)[:, 0], last, relation


def fit(x, y, seed, enabled):
    torch.manual_seed(seed)
    model = Memory()
    assert sum(p.numel() for p in model.parameters()) == 465
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005)
    order = torch.Generator().manual_seed(seed)
    losses = []
    for _ in range(12):
        track = []
        for ix in torch.randperm(len(x), generator=order).split(256):
            optimizer.zero_grad(set_to_none=True)
            logits = model(x[ix], enabled)[0]
            loss = nn.functional.binary_cross_entropy_with_logits(logits, y[ix])
            loss.backward()
            optimizer.step()
            track.append(float(loss.detach()))
        losses.append(np.mean(track))
    return model.eval(), losses


def flatten(model):
    return nn.utils.parameters_to_vector(model.parameters()).detach().numpy().copy()


def reload(vector):
    if vector.shape != (465,) or vector.dtype != np.float32:
        raise ValueError("Unexpected parameter vector")
    model = Memory()
    nn.utils.vector_to_parameters(torch.from_numpy(vector.copy()), model.parameters())
    return model.eval()


@torch.no_grad()
def infer(models, x, order):
    z = torch.from_numpy(x).float()
    perm = z[torch.arange(len(z))[:, None], torch.from_numpy(order)]
    result = [
        model(batch, active)
        for model, batch, active in (
            (models[0], z, True),
            (models[1], z, False),
            (models[0], z, False),
            (models[0], perm, True),
        )
    ]
    probs = torch.stack([item[0] for item in result]).sigmoid().numpy()
    states = torch.stack([torch.cat(item[1:], dim=1) for item in result]).numpy()
    return np.concatenate([data.direct(x), probs]), states


def replay(seed, x, y, variants, order):
    trained = [fit(x, y, seed, enabled) for enabled in (True, False)]
    models = [item[0] for item in trained]
    weights = np.stack([flatten(model) for model in models])
    check = infer(models, variants[0], order)
    models = [reload(w) for w in weights]
    preds, states = map(
        np.stack, zip(*(infer(models, v, order) for v in variants), strict=True)
    )
    np.testing.assert_array_equal(check[0], preds[0])
    np.testing.assert_array_equal(check[1], states[0])
    return weights, np.array([item[1] for item in trained]), preds, states


def unique_rows(x):
    return set(map(bytes, x))


def report():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    train, y = data.training()
    x = data.blind()
    bad, restored = data.revision(x)
    assert np.array_equal(x, restored)
    assert not (unique_rows(train) & unique_rows(x))
    order = data.permutation(len(x))
    cost = data.policy_cost()
    trained = []
    for seed in SEEDS:
        trained.append(
            replay(
                seed,
                torch.from_numpy(train).float(),
                torch.from_numpy(y).float(),
                (x, bad, restored),
                order,
            )
        )
        print("Fitted and reloaded", seed, flush=True)
    weights, losses, probs, states = map(np.stack, zip(*trained, strict=True))
    choices = data.select(probs, cost)
    raw = {
        "x": x,
        "badX": bad,
        "restoredX": restored,
        "permutation": order,
        "policyCosts": cost,
        "trainX": train,
        "trainY": y,
        "weights": weights,
        "logLoss": losses,
    }
    for i, (p, c, s) in enumerate(
        (
            ("probabilities", "choices", "states"),
            ("badProbabilities", "badChoices", "badStates"),
            ("restoredProbabilities", "restoredChoices", "restoredStates"),
        )
    ):
        raw[p] = probs[:, i]
        raw[c] = choices[:, i]
        raw[s] = states[:, i]
    pdelta = float(np.max(np.abs(probs[:, 0] - probs[:, 2])))
    sdelta = float(np.max(np.abs(states[:, 0] - states[:, 2])))
    changed = (np.abs(probs[:, 0, 8] - probs[:, 1, 8]) > 1e-6).sum(-1)
    policy_change = (choices[:, 0, 8] != choices[:, 1, 8]).sum(-1)
    all_restored = bool(
        np.array_equal(choices[:, 0], choices[:, 2]) and max(pdelta, sdelta) <= 1e-6
    )
    return {
        "run": 5772,
        "registration": REG,
        "seeds": SEEDS,
        "arms": ARMS,
        "epochs": 12,
        "batch": 256,
        "parameters": 465,
        "lr": 0.005,
        "development": data.base.pred.BASE,
        "train": len(train),
        "test": len(x),
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "policyCosts": cost.tolist(),
        "probabilityError": pdelta,
        "stateError": sdelta,
        "restored": all_restored,
        "changed": changed.tolist(),
        "changedPolicy": policy_change.tolist(),
        "axes": "probabilities and choices=seed,arm,history; weights=seed,[relation,plain],parameters; states=seed,last four arms,history,[last8,relation8]; policyCosts=[unchanged,changed],policy",
    }, raw


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    store_results(*report(), DEST, KEYS)
