"""R746. Sensitivity to the prior chance of retrieving a relevant episode."""

from pathlib import Path

import rtm_misbound_experience as mis
import torch

b = mis.b
RATES = (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 1.0)


def grid(first, prior, rows, ledger):
    models = [mis.FIXED(p, prior) for p in (first, prior)]
    log_odds = first.new_tensor(RATES).logit()
    predictions = []
    for i, (obs, base, point, reported) in enumerate(rows):
        scores = []
        for model in models:
            model.observe(obs, base)
            memory = model.finish(point, reported, ledger.get(i))[0]
            scores.append(memory[1::2].sum())
        log_odds = log_odds + models[0].normalizer.log() - models[1].normalizer.log()
        predictions.append(torch.lerp(scores[1], scores[0], log_odds.sigmoid()))
    return torch.stack(predictions)


def study(weights, archive):
    losses = []
    for (first, other, prior, rows, ledger), cases, labels in mis.inputs(weights, archive):
        scores = torch.stack([grid(p, prior, rows, ledger) for p in (first, other)])
        torch.testing.assert_close(
            scores[0, :, -1], first.new_tensor([c["direct"]["gain"] for c in cases]), atol=1e-12, rtol=0
        )
        losses.append((scores - first.new_tensor(labels)[:, None]).square())
    loss = torch.stack(losses, 1)
    assert loss.shape == (2, 32, 64, len(RATES))
    refs = torch.stack([loss[0, :, :, -1], loss[1, :, :, 0]])
    regret = loss - refs.unsqueeze(-1)
    cost = regret.mean((1, 2))
    clean = regret[0].reshape(2, 16, 64, -1).mean((1, 2))
    table = []
    for i, r in enumerate(RATES):
        item = {
            "trust": r,
            "cleanCosts": clean[:, i].tolist(),
            "regret": cost[:, i].tolist(),
            "worst": float(cost[:, i].max()),
            "eligible": bool(clean[:, i].max() <= 0.0005),
        }
        for key, subset in (("all", slice(None)), ("early", slice(8)), ("later", slice(8, None))):
            item[key] = loss[:, :, subset, i].mean((1, 2)).tolist()
        table.append(item)
    best = min(table, key=lambda x: (x["worst"], -x["trust"]))
    safe = min((v for v in table if v["eligible"]), key=lambda x: (x["all"][1], -x["trust"]))
    return {
        "run": 746,
        "seal": archive["seal"],
        "order": ["original", "swapped"],
        "minimax": best["trust"],
        "constrained": safe["trust"],
        "table": table,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    archive = b.fresh.read(Path("research/results/rtm-autoresearch-741-budget-evidence.json.gz"))
    b.decoder.print_report(study(b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS), archive))
