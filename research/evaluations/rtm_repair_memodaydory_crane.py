"""CRANE. Adapt a recurrent belief to a hidden switching rate across tools."""

import json

import rtm_repair_memodaydory_weaver as w
import torch

m = w.m
k = w.k
DT = k.DT
SEEDS = range(1870101, 1870105)
BUDGET = (0, 1, 2, 4, 8)
N = 256
RATES = torch.tensor([0.0, 0.125, 0.375], dtype=DT)


def allocate(stack, words):
    cache = k.t.expand(stack.prev[0], len(words))
    energy = torch.zeros(24, dtype=DT)
    for token in words.T:
        cache = m.advance(stack, cache, token)
        energy += cache.state.flatten(1).square().mean(0)
    return energy.argsort(stable=True)[:12]


def step(old, word, prob, c):
    z = old[:, :9].reshape(-1, 3, 3)
    scores = old[:, 9:]
    evidence = ((2 * prob[word // 2 % 2] - 1) * (2 * (word % 2) - 1))[:, None]
    forecast = z[:, :, c] * (1 - 2 * RATES)
    weight = 1 + forecast * evidence
    new = z.clone()
    new[:, :, c] = (forecast + evidence) / weight
    return torch.cat((new.flatten(1), scores + torch.log(weight / 2)), 1)


def direct(words, prob, log_mass):
    x = torch.cat((torch.zeros((len(words), 9), dtype=DT), log_mass), 1)
    for i, word in enumerate(words[:, 1:25].T):
        x = step(x, word, prob, i % 3)
    return x


def memory(stack, words, prob, log_mass, idx):
    state = m.advance(stack, k.t.expand(stack.prev[0], len(words)), words[:, 0])
    initial = torch.cat((torch.zeros((len(words), 9), dtype=DT), log_mass), 1)
    state = m.patch(state, idx, initial * m.STEP)
    for i, word in enumerate(words[:, 1:].T):
        z = m.slots(state, idx) / m.STEP
        if i < 24:
            z = step(z, word, prob, i % 3)
        state = m.patch(m.advance(stack, state, word), idx, z * m.STEP)
    return m.slots(state, idx) / m.STEP


def posterior(x):
    rho = x[:, 9:].softmax(1)
    return (x[:, :9].reshape(-1, 3, 3) * rho[:, :, None]).sum(1), rho


def infer(stack, idx, words, prob):
    """The last tool's reports are not part of the calibration batch."""
    history = words[:, :8].reshape(-1, words.size(2))
    target = words[:, 8]
    logp = direct(history, prob, torch.zeros((len(history), 3), dtype=DT))[:, 9:].view(
        -1, 8, 3
    )
    preds = {}
    beliefs = {}
    for n in BUDGET:
        prior = logp[:, :n].sum(1)
        current = direct(target, prob, prior)
        values, weights = posterior(current)
        preds[f"mix{n}"] = values
        beliefs[n] = weights
        if n == 8:
            internal = memory(stack, target, prob, prior, idx)
            preds["internal"] = posterior(internal)[0]
            gap = m.gap(current, internal)
    j, s = w.unpack(target)
    for i, key in enumerate(("static", "fixed", "fast")):
        preds[key] = w.bayes(j, s, prob, float(RATES[i]))
    preds["latest"] = s[:, -1] * (prob[j[:, -1]] - 0.5)
    return preds, beliefs, gap


def assess(stack, idx, data, prob, h):
    packed = data.words.view(N, 9, -1)
    predictions, beliefs, gap = infer(stack, idx, packed, prob)
    target = data.truth.view(N, 9, -1)[:, 8]
    j, s = w.unpack(packed[:, 8])
    predictions["oracle"] = w.bayes(
        j, s, torch.tensor([7 / 8, 1 / 4], dtype=DT), float(RATES[h])
    )
    metrics = {}
    for name, z in predictions.items():
        d = w.difference(z, predictions["fixed"], target)
        metrics[name] = {
            **m.metrics(m.classify(z), target),
            "fix": d["fix"],
            "loss": d["loss"],
        }
    return {
        "metrics": metrics,
        "classification": {
            n: int((p.argmax(1) == h).sum()) for n, p in beliefs.items()
        },
        "gap": gap,
        "changed": int(
            (
                m.classify(predictions["internal"]) != m.classify(predictions["mix8"])
            ).sum()
        ),
    }


def run(seed):
    stack = k.t.make(seed)
    train = w.generate(seed + 500, 1, 16)
    prob = w.fit(train)[0]
    idx = allocate(stack, train.words)
    rows = {}
    for i, h in enumerate((0, 1, 3)):
        test = w.generate(seed + 600 + i * 100, h, 24, N * 9)
        rows[str(h)] = assess(stack, idx, test, prob, i)
    return {"prob": prob.tolist(), "slots": idx.tolist(), "results": rows}


def summarize(rows):
    metrics = {}
    for mode in rows[0]["metrics"]:
        parts = [d["metrics"][mode] for d in rows]
        metrics[mode] = {
            k: sum(p[k] for p in parts) for k in ("hits", "joint", "fix", "loss")
        }
        delta = [p["fix"] - p["loss"] for p in parts]
        metrics[mode]["leave_one"] = sum(delta) - max(delta)
        metrics[mode]["each"] = [
            sum(t) for t in zip(*(a["each"] for a in parts), strict=True)
        ]
    return {
        "metrics": metrics,
        "classification": {
            n: sum(r["classification"][n] for r in rows) for n in BUDGET
        },
        "gap": max(d["gap"] for d in rows),
        "changed": sum(r["changed"] for r in rows),
    }


if __name__ == "__main__":
    k.t.setup()
    with torch.no_grad():
        cases = {s: run(s) for s in SEEDS}
        rows = {h: [c["results"][h] for c in cases.values()] for h in ("0", "1", "3")}
        summary = {h: summarize(data) for h, data in rows.items()}
        pooled = [
            {
                "metrics": {
                    key: {
                        **{
                            j: sum(c["results"][h]["metrics"][key][j] for h in rows)
                            for j in ("hits", "joint", "fix", "loss")
                        },
                        "each": [
                            sum(
                                c["results"][h]["metrics"][key]["each"][i] for h in rows
                            )
                            for i in range(3)
                        ],
                    }
                    for key in summary["0"]["metrics"]
                },
                "classification": {
                    n: sum(d["classification"][n] for d in c["results"].values())
                    for n in BUDGET
                },
                "gap": max(d["gap"] for d in c["results"].values()),
                "changed": sum(d["changed"] for d in c["results"].values()),
            }
            for c in cases.values()
        ]
        summary["all"] = summarize(pooled)
        print(
            json.dumps(
                {"cases": cases, "summary": summary}, sort_keys=True, allow_nan=False
            )
        )
