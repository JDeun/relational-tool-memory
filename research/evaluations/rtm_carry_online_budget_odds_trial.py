"""R4913–4920. Check publication, request signed targets, then score the locked policy."""

import argparse
import json
from unittest.mock import patch

import rtm_carry_online_budget_odds_seal as seal
import rtm_carry_online_budget_short_trial as prior
import torch

forecast = seal.forecast
archived = forecast.archived


def evaluate(i, doc, y, record, ref):
    seen = []

    def frozen(current, t, prob):
        assert current is doc
        for step in forecast.changes(current, t, prob):
            digest = forecast.raw.digest(doc["one"][t] + step)
            assert record["hashes"][len(seen)] == digest
            seen.append(digest)
            yield step

    with patch.multiple(archived, inputs=forecast.inputs, changes=frozen):
        panel, sample = archived.evaluate(i, doc, y, ref)
    assert len(seen) == 10 and seen == record["hashes"]
    return panel, sample


def compare(docs, labels, records, seeds):
    # Recompute all unscaled predictions by the older independent scorer.
    # The old predictions are checked only on the original comparison columns.
    ref = {
        "panels": [
            prior.score.panel_scores(d, *p)[0]
            for d, p in zip(docs, labels, strict=True)
        ]
    }
    panels, series = [], []
    for i, (doc, y, record) in enumerate(zip(docs, labels, records, strict=True)):
        panel, sample = evaluate(i, doc, y, record, ref)
        panels.append(panel)
        series.append(sample)
    with patch.object(archived, "SEEDS", seeds):
        return {"panels": panels, **archived.aggregate(panels, series)}


def report(items, key, docs):
    with patch.multiple(
        prior,
        seal=seal,
        panel=seal.panels,
        fresh=seal.domains,
        provider=seal.domains.provider,
    ):
        head, sources, labels = prior.outcomes(items, key)
    records = json.loads(seal.SEAL.read_text())["predictions"]
    return {
        "run": 4920,
        "registration": seal.REGISTER,
        "requests": 65536,
        "histories": 1024,
        "publication": head,
        "seal": key,
        "sources": sources,
        "seeds": seal.SEEDS,
        "draws": 20000,
        "candidates": forecast.CANDIDATES,
        "methods": forecast.METHODS,
        **compare(docs, labels, records, seal.SEEDS),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--acquire")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if not __debug__:
        parser.error("Assertions required")
    if not seal.SEAL.exists():
        parser.error("R4912 commitment required")
    data = seal.load()
    if args.acquire is not None:
        assert args.acquire == data[1]
        with patch.multiple(
            prior,
            seal=seal,
            panel=seal.panels,
            fresh=seal.domains,
            provider=seal.domains.provider,
        ):
            prior.acquire(data[0], data[1])
    else:
        print(json.dumps(report(*data), sort_keys=True, indent=2, allow_nan=False))
