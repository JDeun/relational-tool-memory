"""Allow an independent confirmation to be wrong without deleting older evidence."""

from collections import defaultdict
from functools import partial
from pathlib import Path

import rtm_confirmation_restore as restore
import rtm_product_revision_prospective as trial
import torch

b = restore.b
causes = restore.causes
RATES = (0.0, 0.01, 0.05, 0.125)


class NoisyFilter(causes.Filter):
    def __init__(self, first, prior, *, error):
        super().__init__(first, prior)
        assert 0 <= error <= 0.5
        self.error = error

    def finish(self, point, reported, confirmed):
        if confirmed is not None:
            assert confirmed in (0, 1) and reported in (0, 1)
            # If the inspector and executor share a mask, the probe already pins this bit.
            same = (1 - self.error) if confirmed == reported else self.error
            self.fixed *= same
            self.waiting *= same
            self.active[0] *= same
            self.shared *= same
            matches = (((torch.arange(16) >> point) & 1) == confirmed).double()
            likelihood = self.error + (1 - 2 * self.error) * matches
            self.active[1] *= (self.base @ likelihood)[None, :, None]
            self.fault *= likelihood
        return super().finish(point, reported, None)


def value(mass, point, error):
    """Variance of the forecast across the two possible noisy reports."""
    p = (((torch.arange(16) >> point) & 1) == 1).double()
    positive = mass * (error + (1 - 2 * error) * p)
    negative = mass - positive
    a, b = positive.sum(), negative.sum()
    if min(a, b) <= 0:
        return 0.0
    return float(a * b * (positive[1::2].sum() / a - negative[1::2].sum() / b) ** 2)


def evaluate(weights, archive):
    errors = defaultdict(lambda: defaultdict(list))
    for run, name, cases, inputs, ledger, labels in restore.streams(weights, archive, b.CONFIRM):
        split, group = name.split("-")[1], int(name.split("-")[-1])
        trial.select_fixture(run)
        section = "stable" if run == 737 else "fault" if trial.faulty_channel(split, group) else "change"
        wrong = dict(ledger)
        wrong[sorted(ledger)[2]] ^= 1
        for kind, observed in (("clean", ledger), ("flipped", wrong)):
            for rate in RATES:
                model = partial(NoisyFilter, error=rate) if rate else causes.Filter
                prediction = restore.forecast(restore.replay_fixed(inputs, observed, model))
                if not rate and kind == "clean":
                    ref = torch.tensor([c["direct"]["gain"] for c in cases], dtype=torch.float64)
                    torch.testing.assert_close(ref, prediction, atol=1e-12, rtol=0)
                loss = (prediction - labels).square()
                for key in (section, "all", *(("variable",) if section != "stable" else ())):
                    errors[kind + "-" + key][str(rate)].append(loss)
    table = {key: {r: float(torch.cat(rows).mean()) for r, rows in group.items()} for key, group in errors.items()}
    gains = {k: v["0.0"] - v["0.05"] for k, v in table.items()}
    passed = (
        gains["flipped-all"] >= 0.002
        and min(gains["flipped-" + k] for k in ("variable", "stable")) >= 0
        and min(gains["clean-" + k] for k in ("variable", "stable")) >= -0.0005
    )
    return {
        "run": 739,
        "seal": archive["seal"],
        "cases": 2048,
        "flips": 32,
        "loss": table,
        "gains": gains,
        "replayPass": passed,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    archive = b.fresh.read(Path("research/results/rtm-autoresearch-736-budget-evidence.json.gz"))
    b.decoder.print_report(evaluate(weights, archive))
