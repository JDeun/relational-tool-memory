"""R5186. Jointly train each timing policy with disabled relation reads masked at source."""

import argparse
import json
import sys
from functools import partial
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_gate_phaseablation as swap
import torch

from research.runtime.rtm_masked_phase_trust import MaskedPhaseTrust

REG = "f5fd1b5b7a519405e0bd3bc3e2482a256a057e2c"
LOCK = "29501bf729b60b336fe61d6d711f1b894ff6163fa0be1a5e06141b76cd11d1d0"
fit = swap.fit
cross = fit.cross
basis = fit.basis
MASKS = {"after": 6, "reread": 4, "early": 1}


def masked(panels, a, mode, mask):
    reads = fit.trial.signals(panels, a, "relationOff" if mode == "off" else mode, True)
    return [
        (state, torch.where(swap.MASKS[mask, state // 4, None, None].bool(), v, 0.0))
        for state, v in reads
    ]


def report(folder):
    path = basis.t.path("5185-gate-phaseablation.json")
    assert basis.t.sha(path) == LOCK
    ref = json.loads(path.read_text())
    meta, panels, expanded = cross.load(folder)
    keys = [f"R{v}/{k}" for v in meta["series"] for k in meta["keys"]]
    assert keys == ref["keys"] and ref["registration"] == swap.REG
    targets = [fit.witness.targets(panels[j : j + 4], meta["keys"]) for j in (0, 4, 8)]
    main = np.array([k.endswith("/all") for k in keys])
    certificates = {}
    results = {}
    for a, arm in enumerate(cross.ARMS):
        old = ref["results"][arm]["masks"]
        records = {}
        stats = {}
        for name, mask in MASKS.items():
            bank = {}
            raw = {}
            records[name] = {}
            for mode in cross.MODES:
                reads = masked(panels, a, mode, mask)
                entries = [
                    fit.run(
                        h,
                        expanded,
                        targets,
                        reads,
                        a,
                        mode,
                        True,
                        bank,
                        certificates,
                        gate_factory=partial(MaskedPhaseTrust, mask=mask),
                    )
                    for h in range(3)
                ]
                records[name][mode] = entries
                raw[mode] = np.concatenate([r["scores"] for r in entries])
                for r in entries:
                    for phase in range(3):
                        if not mask & (1 << phase):
                            assert not np.any(r["cuts"][phase])
                print(
                    arm,
                    name,
                    mode,
                    len(certificates),
                    [r["missed"] for r in entries],
                    file=sys.stderr,
                    flush=True,
                )
            for field, index, key in (
                ("allStages", 7, "internal"),
                ("swapped", mask, "internal"),
                ("fixed", 7, "fixed"),
                ("odds", 7, "odds"),
            ):
                raw[field] = (
                    np.array(old[index]["means"][key]).reshape(3, 24).repeat(4, axis=0)
                )
            stats[name] = cross.fit.previous.summarize(raw, main)
            np.testing.assert_allclose(
                stats[name]["means"]["relationOff"],
                old[0]["means"]["internal"],
                atol=1e-12,
                rtol=0,
            )
        results[arm] = {"records": records, **stats}
    return {
        "run": 5186,
        "registration": REG,
        "source": LOCK,
        "keys": keys,
        "clarabel": fit.cone.clarabel.__version__,
        "controls": cross.fit.previous.CONTROLS,
        "masks": MASKS,
        "certificates": certificates,
        "results": results,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--folder", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(report(args.folder), sort_keys=True, allow_nan=False))
