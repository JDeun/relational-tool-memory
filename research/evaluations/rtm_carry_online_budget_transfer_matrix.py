"""R4996–4999. Recover evaluation matrices on the R4920 archive without refitting."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_later as later
import rtm_carry_online_budget_odds_trial as trial
import rtm_carry_online_budget_transfer_duration as duration

REG = duration.REG
ROOT = duration.ROOT
SHA = "1eca4136f3aae43c31622c4803c399e9de9b9f89552e3538b7296059fc57cc68"
REPORT = ROOT / "rtm-autoresearch-4920-odds-trial.json"
seal = trial.seal


def path(i, folder=ROOT):
    return folder / f"rtm-autoresearch-{4996 + i}-transfer-matrix.npz"


def reference():
    assert seal.sha(REPORT) == SHA and seal.sha(seal.SEAL) == duration.LOCK
    return json.loads(REPORT.read_text())


def archive():
    ref = reference()
    items, key, docs = seal.load()
    with patch.multiple(
        trial.prior,
        seal=seal,
        panel=seal.panels,
        fresh=seal.domains,
        provider=seal.domains.provider,
    ):
        pub, hashes, labels = trial.prior.outcomes(items, key)
    assert pub == ref["publication"] and key == ref["seal"]
    assert {str(k): v for k, v in hashes.items()} == ref["sources"]
    return docs, labels


def check_all(doc, y, masks, values, b, c, keys):
    # Full updates are independent of the four corner weights and the reader.
    peak = 0.0
    for t, sched in enumerate(later.old.forecast.SCHEDULES):
        p = doc["one"][t]
        fast = values[1, :, t]
        steps = doc["steps"]
        live = np.arange(64) >= (steps[:, 5] + 2)[:, None, None]
        w = doc["prob"][t][..., None]
        for act in (0, 1):
            weights = np.tile((1.0, 0.0) if act == 0 else (0.0, 1.0), 4)
            projected = (b @ weights - weights @ c @ weights).sum(1)
            after = (
                doc["two"][t] if act == 0 else np.clip(p + (fast[1] - fast[0]), 0, 1)
            )
            change = np.where(
                live, (y[:, None, :] - p) ** 2 - (y[:, None, :] - after) ** 2, 0
            )
            expected = np.sum(change * w, axis=1)
            for j, env in enumerate(later.old.ENVS):
                for phase, mask in masks.items():
                    idx = keys.index(f"{env}/{sched}/{phase}")
                    kept = mask & ((np.arange(256) // 128 == j)[:, None])
                    peak = max(
                        peak,
                        float(abs(projected[:, idx] - expected[kept].mean()).max()),
                    )
    assert peak < 1e-14
    return peak


def build(folder, durations):
    docs, labels = archive()
    for i, (doc, (y, masks)) in enumerate(zip(docs, labels, strict=True)):
        dest = path(i, folder)
        assert not dest.exists()
        ref = duration.check(i, durations)
        with np.load(duration.path(i, durations)) as z:
            values = z["values"]
        reply, _ = trial.forecast.inputs(i, doc)
        keys, b, c, counts, peak, prefix = later.matrices(doc, y, masks, values, reply)
        full = check_all(doc, y, masks, values, b, c, keys)
        assert np.isfinite(b).all() and np.isfinite(c).all()
        assert b.shape == (2, 4, 24, 3, 8, 8) and c.shape == (*b.shape, 8)
        assert keys == sorted(reference()["means"])
        np.savez_compressed(
            dest,
            run=4996 + i,
            registration=REG,
            duration=ref["hash"],
            source=SHA,
            modes=later.origin.MODES,
            groups=later.GROUPS,
            keys=keys,
            arms=later.origin.bound.ARMS,
            methods=later.head.METHODS,
            b=b,
            c=c,
            counts=counts,
            error=peak,
            prefix=prefix,
            full=full,
        )
        print(i, seal.sha(dest), peak, prefix, full, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--durations", type=Path, default=ROOT)
    if not __debug__:
        p.error("Assertions required")
    args = p.parse_args()
    later.head.torch.set_num_threads(1)
    build(args.folder, args.durations)
