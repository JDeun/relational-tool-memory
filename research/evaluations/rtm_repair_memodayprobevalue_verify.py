"""R9018. Audit selected probes before labels, then replay paired-world effects."""

import numpy as np
import rtm_repair_memodayprobevalue_data as data
from rtm_repair_memodaypriority_sql import Service


def _selection(lock, n):
    selected = lock["selected"]
    if (
        selected.shape != (3, n, 7, 8)
        or selected.dtype.kind != "b"
        or np.any(selected.sum(axis=-1) != 4)
    ):
        raise ValueError("Each method must select four groups for another check")
    for arm in (3, 6):
        np.testing.assert_array_equal(
            selected[:, :, arm], selected[:, :, 0], err_msg="shared groups"
        )
    return selected


def _replay(obs, lock):
    """Issue only the 16 initial and four selected queries of each logged path."""
    if set(obs) != {"seeds", "actions", "corrupt", "order"}:
        raise ValueError("Unexpected fields in the evaluation inputs")
    seeds, actions, noise, order = (
        obs[k] for k in ("seeds", "actions", "corrupt", "order")
    )
    if (
        seeds.ndim != 1
        or seeds.dtype.kind not in "iu"
        or not seeds.size
        or np.unique(seeds).size != seeds.size
    ):
        raise ValueError("Distinct synthetic worlds required")
    n = seeds.size
    if (
        actions.shape != (n, 8, 3)
        or actions.dtype.kind not in "iu"
        or (actions < 0).any()
        or (actions >= 8).any()
        or (np.diff(np.sort(actions, axis=-1), axis=-1) == 0).any()
    ):
        raise ValueError("Each group needs three distinct local addresses")
    if (
        noise.shape != actions.shape
        or noise.dtype.kind != "b"
        or np.any(noise.sum((1, 2)) != 6)
    ):
        raise ValueError("Expected six potential probe errors per world")
    if (
        order.shape != (n, 8)
        or order.dtype.kind not in "iu"
        or np.any(np.sort(order, axis=-1) != np.arange(8))
    ):
        raise ValueError("Expected a group order permutation")
    selected = _selection(lock, n)
    logged = lock["observed"]
    if logged.shape != (3, n, 7, 8, 3) or logged.dtype.kind != "i":
        raise ValueError("Expected signed probe responses")
    if np.any(np.abs(logged[..., :2]) != 1) or np.any(logged[..., 2][~selected] != 0):
        raise ValueError("Missing initial probe or unmasked third probe")
    calls = np.zeros((3, n, 7), dtype=np.int64)
    replay = np.zeros_like(logged)
    for regime, world in np.ndindex(3, n):
        with Service(seeds[world], regime) as db:
            for arm in range(7):
                for t in range(3):
                    for g in range(8):
                        if t == 2 and not selected[regime, world, arm, g]:
                            continue
                        # Addresses are distinct, so every local attempt is zero.
                        policy = 8 * g + int(actions[world, g, t])
                        _, b, reply = db.query(policy, 0, noise[world, g, t])
                        replay[regime, world, arm, g, t] = 1 if reply == b else -1
                        calls[regime, world, arm] += 1
    np.testing.assert_array_equal(calls, 20, err_msg="probe budget")
    np.testing.assert_array_equal(logged, replay, err_msg="observed probe replay")
    return calls


def _paired(hits):
    draws = np.random.default_rng(901405).integers(512, size=(4096, 512))
    differences = hits[:, :, :1] - hits
    ci = np.empty((3, 7, 2))
    for r, k in np.ndindex(3, 7):
        ordered = np.sort(differences[r, :, k][draws].sum(axis=1))
        for end, tail in enumerate((1, 39)):
            i, rem = divmod((len(ordered) - 1) * tail, 40)
            ci[r, k, end] = ((40 - rem) * ordered[i] + rem * ordered[i + 1]) / (
                40 * 512
            )
    return differences.sum(axis=1) / 512, ci


def check(lock, source, expected):
    selected = _selection(lock, 512)
    p = lock["prob"]
    if (
        p.shape != (3, 512, 7, 64)
        or p.dtype != np.float64
        or not np.isfinite(p).all()
        or (p < 0).any()
        or (p > 1).any()
    ):
        raise ValueError("Invalid source probabilities")
    if (
        source.shape != (3, 512, 64)
        or source.dtype.kind not in "iu"
        or not np.isin(source, (0, 1)).all()
    ):
        raise ValueError("Invalid source labels")
    truth = source[:, :, None, :]
    hits = 64 - np.count_nonzero((p > 0.5 + 1e-12) != truth, axis=-1)
    error = np.where(truth == 1, 1.0 - p, p)
    brier = np.square(error).sum(axis=(1, 3)) / (512 * 64)
    # Both selection sets have size four, so a mismatch removes two from the
    # symmetric difference for each shared group.
    outside = np.count_nonzero(selected != selected[:, :, :1], axis=(1, 3))
    delta, ci = _paired(hits)
    wins = (delta >= 0.5) & (ci[..., 0] > 0)
    passed = wins[:, 1] & wins[:, 2]
    checked = {
        "meanHits": hits.sum(axis=1) / 512,
        "brier": brier,
        "delta": delta,
        "ci": ci,
        "agreement": 4 - outside / (2 * 512),
        "passed": passed,
        "strong": passed & wins[:, 4] & wins[:, 5] & wins[:, 6],
    }
    if checked.keys() != expected.keys():
        raise ValueError("Missing or unverified R9017 field")
    for key, value in checked.items():
        np.testing.assert_equal(expected[key].shape, value.shape, err_msg=key)
        if value.dtype.kind == "f":
            np.testing.assert_allclose(
                expected[key], value, rtol=1e-12, atol=1e-12, err_msg=key
            )
        else:
            np.testing.assert_array_equal(
                expected[key], value, strict=True, err_msg=key
            )
    return checked


def report():
    obs, lock = data.read(9014), data.read(9016)
    if obs["seeds"].shape != (512,):
        raise ValueError("Expected 512 paired worlds")
    calls = _replay(obs, lock)
    checked = check(lock, data.labels(obs["seeds"]), data.read(9017))
    return {
        "run": 9018,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (9014, 9015, 9016, 9017)],
        "layout": (
            "Per regime, each method used 20 probes per world. Replayed signed "
            "observations at selected addresses only, then checked agreement, "
            "source accuracy and paired-world intervals."
        ),
    }, {
        "reproduced": np.ones(3, dtype=bool),
        "calls": calls.sum(axis=(1, 2)),
        "passed": checked["passed"],
        "strong": checked["strong"],
    }


if __name__ == "__main__":
    data.io.save(data.file(9018, "verify"), *report())
