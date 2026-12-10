import argparse
import hashlib
import json
from pathlib import Path
from time import monotonic

import torch


PENALTY = 0.001
MAX_ITER = 128


def fit_readout(prior, features, counts):
    weights = torch.zeros((64, 5), dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS([weights], max_iter=MAX_ITER, history_size=10,
                                  tolerance_grad=1e-10, tolerance_change=1e-14,
                                  line_search_fn="strong_wolfe")
    mass = counts.sum()
    calls = 0

    def evaluate():
        nonlocal calls
        calls += 1
        optimizer.zero_grad(set_to_none=True)
        probabilities = (prior + features @ weights).log_softmax(dim=1)
        loss = -(counts * probabilities).sum() / mass + PENALTY * weights.square().sum() / 2
        loss.backward()
        return loss

    before = optimizer.step(evaluate).item()
    after = evaluate().item()
    gradient = weights.grad.abs().max().item()
    assert after <= before and gradient <= 1e-6, (before, after, gradient)
    metrics = {"initialLoss": before, "finalLoss": after, "maxGradient": gradient,
               "iterations": optimizer.state[weights]["n_iter"], "evaluations": calls}
    return weights.detach(), metrics


def direct_readout(package, source_digest):
    assert package["schema"] == "rtm/m4-qwen-bridge-input/1" and package["device"] == "cpu"
    assert len(package["trainStates"]) == 224 and len(package["states"]) == 128
    assert set(package["trainStates"]).isdisjoint(package["states"])
    assert list(package["vectors"]) == list(package["work"])
    assert len(package["work"]) == 7 and max(package["forecastErrors"].values()) <= 1e-8
    torch.set_num_threads(1)
    start = monotonic()
    prior = torch.tensor(package["prior"], dtype=torch.float64)
    counts = torch.tensor(package["trainCounts"], dtype=torch.float64)
    assert prior.shape == (352, 5) and counts.shape == (224, 5)
    assert (prior > 0).all() and (counts >= 0).all() and (counts.sum(dim=1) > 0).all()

    n = len(counts)
    final = prior[n:]
    log_prior = prior.log()
    predictions, correction, training = {}, {}, {}
    zero_error = 0.0
    for name, record in package["vectors"].items():
        fitted, wrong, restored = (torch.tensor(record[key], dtype=torch.float64)
                                   for key in ("fitAndFinal", "wrong", "restored"))
        assert fitted.shape == (352, 64) and wrong.shape == restored.shape == (128, 64)
        train_blocks = fitted[:n].reshape(n, 2, 32)
        rms = train_blocks.square().mean(dim=(0, 2)).sqrt().clamp_min(1e-12)
        scales = rms.repeat_interleave(32)
        weights, training[name] = fit_readout(log_prior[:n], fitted[:n] / scales, counts)

        def predict(memory):
            return 0.99 * (log_prior[n:] + (memory / scales) @ weights).softmax(dim=1) + 0.01 * final

        clean = predict(fitted[n:])
        zero_error = max(zero_error, (predict(torch.zeros_like(wrong)) - final).abs().max().item())
        correction[name] = {"wrongDelta": (predict(wrong) - clean).abs().max().item(),
                            "restoreError": (predict(restored) - clean).abs().max().item()}
        predictions[name] = clean.tolist()
    predictions["unit"] = package["prior"][n:]
    elapsed = monotonic() - start
    assert zero_error <= 1e-7 and elapsed <= 30
    identity = {key: package[key] for key in ("fixtureDigest", "states", "searchGroups", "support", "work")}
    return {"schema": "rtm/m4-learned-families/1", "variant": "linear-memory", **identity,
            "device": "cpu", "forecasts": predictions, "linear": {
                "precision": "float64", "pytorch": torch.__version__, "sourceDigest": source_digest,
                "standaloneForecastErrors": package["forecastErrors"], "seconds": elapsed,
                "trainStates": n, "penalty": PENALTY, "maxIterations": MAX_ITER,
                "zeroError": zero_error, "correctionSource": package["correction"],
                "correction": correction, "training": training}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--memory", type=Path, required=True)
    args = parser.parse_args()
    raw = args.memory.read_bytes()
    result = direct_readout(json.loads(raw), hashlib.sha256(raw).hexdigest())
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
