"""R867. Reconstruct two incompatible signed histories at the same inspection slot."""

import argparse
from pathlib import Path

import numpy as np
import rtm_pair_invalidated as audit
import rtm_pair_prospective as pilot
import torch

b, signed, ROOT = audit.b, audit.trial, audit.ROOT
confirm, receipt = signed.trial, signed.study.check


def replacement(weights, groups, i):
    rows = []
    trial = receipt.trial
    for run in pilot.study.RUNS:
        trial.select_fixture(run)
        scopes = groups[str(run)]
        lookup = {(s["split"], s["group"]): s for s in scopes}
        masks = {
            key: trial.calibration_masks(s["meta"], s["events"] + [s["donor"]], *key) for key, s in lookup.items()
        }
        assert len(lookup) == len(scopes) == 16
        for s in scopes:
            g = len(rows)
            h, a = (g + i) % 4, (g // 4 + i) % 2
            flags = np.asarray(pilot.pair.PAIRS[h]) == 0
            if flags[a]:
                rows.append(None)
                continue
            old, new = [(s["split"], (s["group"] + offset) % 8) for offset in ((3, 1), (5, 7))[a]]
            assert not receipt.open_record(lookup[old], s, a)
            assert not receipt.open_record(lookup[new], s, a)
            assert receipt.instance(lookup[old], a) != receipt.instance(lookup[new], a)
            t, c = pilot.pair.group(pilot.study.regime.ret, weights, s, masks | {old: masks[new]})
            p, z = t[None, pilot.pair.INDEX].transpose(3, 0, 1, 4, 2)
            raw = pilot.task.encode(p[:, :, :8], z[:, :, :8], np.array([c]))
            row = confirm.update.encode(raw[0, h], flags[None, :])[:, a, 1]
            rows.append(row)
    assert len(rows) == 32 and sum(x is None for x in rows) == 16
    return np.concatenate([x for x in rows if x is not None])


def data():
    batch, refs = audit.data()
    s, _ = signed.published()
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    assert s["weights"] == weights.digest
    rows = []
    for i, v in enumerate((*confirm.update.TEST, *confirm.COHORTS)):
        if v in confirm.COHORTS:
            groups = s["entries"][str(v)]["data"]["groups"]
            context = confirm.active(v)
        else:
            groups = confirm.update.read(v)["sealed"]["data"]["groups"]
            context = confirm.rep.activate(v)
        with context:
            rows.append(replacement(weights, groups, i % 4 + 4))
    x = np.asarray(batch["original"])
    alt = np.concatenate(rows)
    assert alt.shape == x.shape == (1024, 16)
    np.testing.assert_allclose(alt[:, 8:], x[:, 8:], rtol=0, atol=1e-12)
    return batch | {"changed": alt.tolist()}, refs


def differences(batch):
    d = np.abs(np.asarray(batch["original"]) - np.asarray(batch["changed"]))
    return [
        {
            "postMax": float(q[:, 8:].max()),
            "unchanged": int((q[:, :8].max(-1) <= 1e-12).sum()),
            "identical": int((q[:, :8].max(-1) == 0).sum()),
        }
        for q in np.split(d, 2)
    ]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path)
    p.add_argument("--proofs", nargs=2, type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    batch, refs = data()
    if args.output:
        b.fresh.write(args.output, batch)
        print(signed.digest(batch), differences(batch))
    else:
        paths = args.proofs or [ROOT / f"rtm-autoresearch-867-{name}.json.gz" for name in confirm.MODELS]
        result = audit.score(paths, batch, refs, 867)
        b.decoder.print_report(result | {"inputDifferences": differences(batch)})
