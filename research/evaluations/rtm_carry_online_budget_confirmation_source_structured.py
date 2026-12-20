"""R5672. Learn two independent finite priors from predictive supervision."""

import numpy as np
import rtm_carry_online_budget_confirmation_source_archive_score as old
import rtm_carry_online_budget_confirmation_source_coherence as audit
import torch
from torch.nn import functional as F

source, check = old.source, old.check
REG = "9a68895dd75362829b1a45c2971f1759564c5dfc"
LOCK = "7af3d5b3299098c7bbd20a04ad42edb1a2ac7673f217761920131ebf07b086eb"
DEST = check.ROOT / "rtm-autoresearch-5672-confirmation-source-structured.json"
RAW = DEST.with_suffix(".npz")
SEEDS = (567200, 567201, 567202)
INIT = (0.125, 0.375, 0.625, 0.875, 0.2, 0.25, 0.5, 0.5, 0.8, 0.25)
STEPS = 800


def evidence(states, n=16):
    k, a, x, c, z = states.T
    if not ((x >= 0) & (x <= a) & (a <= k) & (z >= 0) & (z <= c) & (c <= n - k)).all():
        raise ValueError("Illegal observations")
    return torch.tensor(
        np.column_stack((k, n - k, x, a - x, z, c - z)), dtype=torch.float64
    )


def posterior(x, logits):
    # The binomial constants cancel for every fixed history. Shared t,v
    # weights keep the dependence between two kinds of source inspections.
    positive, negative = F.logsigmoid(logits), F.logsigmoid(-logits)
    mismatch = torch.stack((positive[:4], negative[:4]))
    counts = torch.stack(
        (positive[4::2], negative[4::2], positive[5::2], negative[5::2])
    )
    probs = logits.sigmoid()
    m = (x[:, :2] @ mismatch).softmax(-1) @ probs[:4]
    tv = (x[:, 2:] @ counts).softmax(-1) @ probs[4:].reshape(3, 2)
    t, v = tv.unbind(-1)
    return torch.stack(((1 - m) * (1 - v), m * (1 - t), m * t, (1 - m) * v), -1)


def train(seed, x, joint):
    rng = torch.Generator().manual_seed(seed)
    initial = torch.tensor(INIT, dtype=torch.float64).logit() + 0.1 * torch.randn(
        10, dtype=torch.float64, generator=rng
    )
    w = torch.nn.Parameter(initial.clone())
    opt = torch.optim.Adam([w], lr=0.02)
    history = np.empty(STEPS)
    for i in range(STEPS):
        opt.zero_grad(set_to_none=True)
        p = posterior(x, w)
        loss = -(joint * p.log()).sum()
        loss.backward()
        opt.step()
        history[i] = loss.item()
    with torch.no_grad():
        prob = posterior(x, w).numpy()
    if not np.isfinite(history).all() or not (prob > 0).all():
        raise ArithmeticError("Nonfinite fit")
    return prob, history, initial.numpy(), w.detach().numpy()


def report():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    source.prev.verify(old.DEST, LOCK)
    source.prev.verify(old.old.DEST, old.LOCK)
    with np.load(old.old.RAW) as f, np.load(old.RAW) as g:
        states, joint, ref, prior = [
            f[k] for k in ("states", "joint", "exact", "prediction")
        ]
        child = g["child"]
    np.testing.assert_array_equal(child, old.planner.graph(states))
    x = evidence(states)
    prob, loss, initial, params = map(
        np.stack,
        zip(*(train(s, x, torch.from_numpy(joint)) for s in SEEDS), strict=True),
    )
    mass = joint.sum(1)

    def inspect(p):
        return audit.diagnostic(states, child, p, ref, mass)

    baseline = inspect(ref)
    results = [inspect(p) for p in prob]
    original = [inspect(p) for p in prior]

    def passed(d):
        return max(d["mRange"], *d["residualMax"]) <= 1e-10

    if not passed(baseline):
        raise ArithmeticError("Incoherent reference")
    ce = -(joint * np.log(prob)).sum((1, 2))
    doc = {
        "run": 5672,
        "registration": REG,
        "source": LOCK,
        "training": old.LOCK,
        "seeds": SEEDS,
        "fields": old.old.FIELDS,
        "steps": STEPS,
        "initial": INIT,
        "new": results,
        "previous": original,
        "reference": baseline,
        "coherent": all(map(passed, results)),
        "learnedCE": ce.tolist(),
        "probabilities": torch.from_numpy(params).sigmoid().tolist(),
        "axes": {
            "logits": "seed m0 m1 m2 m3 t0 v0 t1 v1 t2 v2 (ten entries per seed)",
            "start": "same layout as logits, includes jitter",
            "loss": "seed step",
            "prediction": "seed state cell",
            "residualMax": "maximum over legal states and cells per branch (mismatch,match)",
            "residualRMS": "root mean square under conditional training state weights and uniform cells",
            "referenceMax": "as residualMax but reference branch weights",
            "referenceRMS": "as residualRMS but reference branch weights",
        },
    }
    return doc, {"logits": params, "prediction": prob, "start": initial, "loss": loss}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    source.store_results(
        *report(),
        DEST,
        (
            "run",
            "registration",
            "source",
            "training",
            "seeds",
            "fields",
            "steps",
            "initial",
        ),
    )
