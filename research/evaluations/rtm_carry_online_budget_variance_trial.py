"""R5260–5264. Check publication before requesting outcomes, then score the variance penalty."""

import argparse
import json
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_short_trial as prior
import rtm_carry_online_budget_variance_score as score
import rtm_carry_online_budget_variance_seal as seal
import torch

panel = seal.panels
fresh = seal.domains
provider = fresh.provider
forecast = seal.forecast


def decode(item, arc, key):
    v = item["version"]
    assert arc["run"] == v and arc["seal"] == key
    assert len(arc["publication"]) == 40 and set(arc["outcomes"]) == {"795", "796"}
    ids, labels, phases = [], [], []
    with fresh.active(v):
        for run in (795, 796):
            provider.select_fixture(run)
            groups = item["data"]["groups"][str(run)]
            packets = arc["outcomes"][str(run)]
            assert len(packets) == len(groups) == 16
            for group in groups:
                meta, split, g = group["meta"], group["split"], group["group"]
                replies = packets[meta["name"]]
                ids.extend(p["receipt"]["attempt"] for p in replies)
                labels.append(
                    [
                        provider.verified_outcome(meta, row, p, key, split)
                        for row, p in zip(group["rows"], replies, strict=True)
                    ]
                )
                phase = np.zeros(64, int)
                if run == 795:
                    start, end, _ = provider.excursion(provider.domain(split), g)
                    if fresh.VERSIONS.index(v) % 8 >= 4:
                        assert (
                            19 <= start <= 22 or 40 <= start <= 43
                        ) and end - start in (1, 4, 9, 12)
                    else:
                        assert 4 <= start <= 36 and 8 <= end - start <= 20
                    kind = 2 if provider.faulty_channel(split, g) else 1
                    phase[start:end] = kind
                    phase[end:] = kind + 2
                phases.append(phase)
    assert ids == panel.prior.panel.attempts(item) and np.shape(labels) == (32, 64)
    return np.asarray(labels), np.array(phases)


def trial_context():
    return patch.multiple(
        prior, seal=seal, panel=panel, fresh=fresh, provider=provider, decode=decode
    )


def report(items, key, docs):
    with trial_context():
        head, files, labels = prior.outcomes(items, key)
    predictions = json.loads(seal.SEAL.read_text())["predictions"]
    panels = []
    series = []
    for i, (doc, pair, record) in enumerate(
        zip(docs, labels, predictions, strict=True)
    ):
        result, sample = score.evaluate(
            i, doc, pair, record, forecast.duration.verify(i)
        )
        panels.append(result)
        series.append(sample)
    assert len(panels) == 4 and len(files) == 32
    return {
        "run": 5264,
        "registration": seal.REGISTER,
        "requests": 65536,
        "histories": 1024,
        "publication": head,
        "seal": key,
        "sources": files,
        "seeds": seal.SEEDS,
        "draws": 20000,
        "candidates": forecast.CANDIDATES,
        "methods": forecast.METHODS,
        "panels": panels,
        **score.aggregate(panels, series),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--acquire")
    args = p.parse_args()
    if not __debug__ or not seal.SEAL.exists():
        p.error("Requires assertions and the R5259 commitment")
    torch.set_num_threads(1)
    data = seal.load()
    if args.acquire is None:
        print(json.dumps(report(*data), sort_keys=True, indent=2, allow_nan=False))
    else:
        assert args.acquire == data[1]
        with trial_context():
            prior.acquire(data[0], data[1])
