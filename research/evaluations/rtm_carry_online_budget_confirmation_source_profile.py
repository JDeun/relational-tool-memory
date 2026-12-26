"""R5677. Factor source multiplicity into content and counts without refitting."""

from dataclasses import replace

import numpy as np
import rtm_carry_online_budget_confirmation_source_fusion_score as old
import rtm_carry_online_budget_confirmation_source_profile_writer as writer
import torch

from rtm_model.memory import Observation

source, check = old.source, old.check
binding = writer.binding
REG = "25a6b1404926e37fa2642564a5d2c4334c37ac0f"
LOCK = "e3a37e91871c14a1b52f057c65925eb37d15b5bc5a8f4b43fc481baf1c33537c"
DEST = check.ROOT / "rtm-autoresearch-5677-confirmation-source-profile.json"
RAW = DEST.with_suffix(".npz")
SIZES = ((1, 1), (2, 2), (4, 1), (1, 5), (4, 4))
PANELS = ("agree", "conflict")
CHECKS = ("copy", "rename", "swap", "restore")


def records(case, panel, index):
    if case not in binding.CASES or panel not in PANELS or index not in range(5):
        raise ValueError("Unknown source layout")
    k, a, r, c = case
    sizes = SIZES[index] if panel == "agree" else (4, 4)
    raw = []
    for initial, n in enumerate(sizes):
        for j in range(n):
            group = f"source-{j}-{a ^ initial}"
            report = r ^ int(panel == "conflict" and j < index)
            for t in (0, 1):
                result = initial ^ (t * report)
                raw.append(
                    Observation(
                        f"row-{j}-{initial}-{t}",
                        group,
                        binding.descriptor(k, t),
                        result,
                    )
                )
    return (*raw, Observation("C", "single", binding.descriptor(k, 0), c))


def variants(rows):
    # Rename both observation IDs and source names, reversing the canonical sort.
    names = sorted({x.group for x in rows})
    renamed = tuple(
        replace(
            x, group=str(names.index(x.group) + 90), identity=f"x{len(rows) - i:03d}"
        )
        for i, x in enumerate(rows)
    )[::-1]
    copied = (
        *rows,
        *(
            replace(x, identity="copy" + x.identity)
            for x in rows
            if x.group == rows[0].group
        ),
    )

    def flip(row):
        return (
            replace(row, group=row.group[:-1] + str(1 - int(row.group[-1])))
            if row.descriptor[4]
            else row
        )

    bad = tuple(map(flip, rows))
    restored = tuple(map(flip, bad))
    if restored != rows:
        raise ValueError("Correction failed to restore source IDs")
    return copied, renamed, bad, restored


def extract(data, seed, mode, rows):
    e, r, y = writer.read(
        data,
        seed,
        mode,
        rows,
        [binding.descriptor(k, 1) for k, _, _, _ in binding.CASES],
    )
    return np.concatenate((e.numpy(), r.numpy(), y.sigmoid().numpy()[:, None]), axis=-1)


def catalogs():
    rows = []
    counts = np.zeros((2, 5, 32, 2, 2), dtype=np.int64)
    for panel, p in enumerate(PANELS):
        batch = []
        for i in range(5):
            layout = [records(case, p, i) for case in binding.CASES]
            for h, case in enumerate(binding.CASES):
                r = case[2]
                counts[panel, i, h] = writer.counts(layout[h]).numpy()
                for x in range(2):
                    expected = (SIZES[i][x], 0) if p == "agree" else (4 - i, i)
                    np.testing.assert_array_equal(
                        counts[panel, i, h, x, [x ^ r, 1 ^ x ^ r]], expected
                    )
            batch.append(layout)
        rows.append(batch)
    return rows, counts


def report():
    torch.set_num_threads(1)
    source.prev.verify(old.DEST, LOCK)
    path = old.base.old.old.WRITER.with_suffix(".npz")
    if check.sha(path) != old.WRITER:
        raise ValueError("Unexpected trained writer")
    rows, counts = catalogs()
    channels = np.empty((3, 4, 2, 5, 32, 65))
    checks = np.empty((3, 4, 4, 32, 65))
    with np.load(path) as data:
        for seed in range(3):
            e, r, y = old.ledger.inputs(data, seed)
            ref = np.concatenate((e.numpy(), r.numpy(), y.numpy()[..., None]), axis=-1)
            for m, mode in enumerate(writer.MODES):
                for panel, i in np.ndindex(2, 5):
                    channels[seed, m, panel, i] = extract(
                        data, seed, mode, rows[panel][i]
                    )
                for i, layout in enumerate(
                    zip(*(variants(x) for x in rows[0][1]), strict=True)
                ):
                    result = extract(data, seed, mode, list(layout))
                    other = channels[seed, m, 0, 1]
                    if CHECKS[i] == "swap":
                        other = other[list(old.ledger.SWAP)]
                    checks[seed, m, i] = result - other
            np.testing.assert_allclose(
                channels[seed, 0, 0, :2], ref[[0, 2]], rtol=0, atol=1e-10
            )
            np.testing.assert_allclose(
                channels[seed, :, 0, 0],
                np.broadcast_to(ref[0], (4, 32, 65)),
                rtol=0,
                atol=1e-10,
            )
    # The two enumerations of a four-pair profile have the same sufficient counts.
    np.testing.assert_allclose(
        channels[:, :, 0, -1], channels[:, :, 1, 0], rtol=0, atol=1e-10
    )
    np.testing.assert_allclose(
        channels[:, :, 1],
        np.take(channels[:, :, 1, ::-1], old.ledger.SWAP, axis=3),
        rtol=0,
        atol=1e-10,
    )
    change = np.abs(channels[:, :, 0] - channels[:, 0:1, 0, :1])
    drift = np.stack(
        [
            change[..., sl].max((-2, -1))
            for sl in (slice(32), slice(32, 64), slice(64, 65))
        ],
        -1,
    )
    error = float(abs(checks).max())
    if not np.isfinite(channels).all() or not error <= 1e-10:
        raise ValueError("Failed symmetry checks")
    doc = {
        "run": 5677,
        "registration": REG,
        "source": LOCK,
        "writer": old.WRITER,
        "seeds": binding.SEEDS,
        "modes": writer.MODES,
        "panels": PANELS,
        "sizes": SIZES,
        "checks": CHECKS,
        "maximumControlError": error,
        "drift": drift.tolist(),
        "stable": bool(drift[:, 3, :, :2].max() <= 1e-10),
        "axes": {
            "channels": "seed mode panel layout case (32 experience, 32 relation, original probability)",
            "counts": "panel layout case condition0 condition1",
            "difference": "seed mode check case channel",
            "drift": "seed mode agreement_layout (max experience, relation, probability)",
        },
    }
    return doc, {
        "channels": channels,
        "counts": counts,
        "difference": checks,
        "cases": binding.CASES,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    source.store_results(
        *report(),
        DEST,
        (
            "run",
            "registration",
            "source",
            "writer",
            "seeds",
            "modes",
            "panels",
            "sizes",
            "checks",
        ),
    )
