"""Infer persistent unreliability of a backup channel from observed non-target evidence."""

from collections import defaultdict
from functools import partial
from pathlib import Path

import rtm_noisy_confirmation as noise
import rtm_product_revision_prospective as trial
import torch

b = noise.b
restore = noise.restore


class Adaptive:
    def __init__(self, first, prior, mixture=0.08):
        self.models = [noise.NoisyFilter(first, prior, error=r) for r in (0.0, 0.125)]
        self.weights = first.new_tensor([1 - mixture, mixture])

    def observe(self, table, base):
        for model in self.models:
            model.observe(table, base)

    def finish(self, point, reported, confirmed):
        predictions = [model.finish(point, reported, confirmed) for model in self.models]
        self.weights *= torch.stack([m.normalizer for m in self.models])
        self.weights /= self.weights.sum()
        clean, noisy = predictions
        p = float(self.weights[1])
        return torch.lerp(clean[0], noisy[0], p), clean[1] * (1 - p) + noisy[1] * p, clean[2] * (1 - p) + noisy[2] * p


FIXED = partial(noise.NoisyFilter, error=0.01)


def study(weights, archive):
    errors = defaultdict(lambda: defaultdict(list))
    for run, _, cases, inputs, ledger, labels in restore.streams(weights, archive, b.CONFIRM):
        trial.select_fixture(run)
        erroneous = dict(ledger)
        erroneous[sorted(ledger)[2]] ^= 1
        for which, observed in (("clean", ledger), ("flipped", erroneous)):
            for name, model in (("adaptive", Adaptive), ("fixed", FIXED)):
                prediction = restore.forecast(restore.replay_fixed(inputs, observed, model))
                loss = (prediction - labels).square()
                errors[which + "-all"][name].append(loss)
                errors[which + ("-variable" if run == 736 else "-stable")][name].append(loss)
    table = {k: {name: float(torch.cat(v).mean()) for name, v in group.items()} for k, group in errors.items()}
    gains = {k: v["fixed"] - v["adaptive"] for k, v in table.items()}
    passed = gains["flipped-all"] >= 0.0005 and min(gains["clean-stable"], gains["clean-variable"]) >= -0.0005
    return {
        "run": 740,
        "cases": 2048,
        "seal": archive["seal"],
        "loss": table,
        "gains": gains,
        "adaptiveSelected": passed,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    archive = b.fresh.read(Path("research/results/rtm-autoresearch-736-budget-evidence.json.gz"))
    b.decoder.print_report(study(b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS), archive))
