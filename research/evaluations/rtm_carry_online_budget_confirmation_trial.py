"""R5473. Decode signed tool outcomes only after verification of the R5472 publication."""

import argparse
import json
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_confirmation_seal as seal
import rtm_carry_online_budget_short_trial as prior
import torch

fresh = seal.domains
panel = seal.panels
score = seal.score
provider = fresh.provider


def decode(item, arc, key):
    v = item["version"]
    assert arc["run"] == v and arc["seal"] == key and v in fresh.VERSIONS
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
                            12 <= start <= 15 or 37 <= start <= 40
                        ) and end - start in (2, 5, 10, 15)
                    else:
                        assert 4 <= start <= 36 and 8 <= end - start <= 20
                    kind = 2 if provider.faulty_channel(split, g) else 1
                    phase[start:end] = kind
                    phase[end:] = kind + 2
                phases.append(phase)
    assert ids == panel.prior.panel.attempts(item) and np.shape(labels) == (32, 64)
    return np.asarray(labels), np.asarray(phases)


def context():
    return patch.multiple(
        prior, seal=seal, panel=panel, fresh=fresh, provider=provider, decode=decode
    )


def report(items, key):
    with context():
        head, files, labels = prior.outcomes(items, key)
    samples = []
    for i, (y, masks) in enumerate(labels):
        with np.load(seal.m.path(i)) as z:
            samples.append(score.reduce_panel(z["conditional"], y, masks))
    return {
        "run": 5473,
        "registration": seal.REGISTER,
        "publication": head,
        "seal": key,
        "sources": files,
        "requests": 65536,
        "histories": 1024,
        **score.summarize(samples),
    }


def main(acquire):
    if not __debug__ or not seal.SEAL.exists():
        raise RuntimeError("R5472 commitment and assertions required")
    items, key = seal.load()
    if acquire is None:
        print(json.dumps(report(items, key), indent=2, sort_keys=True, allow_nan=False))
    else:
        if acquire != key:
            raise ValueError("Commitment mismatch")
        # prior.acquire verifies origin HEAD and every local file against that tree
        # before asking the first tool for any new outcome.
        with context():
            prior.acquire(items, key)


if __name__ == "__main__":
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--acquire")
    torch.set_num_threads(1)
    main(p.parse_args().acquire)
