"""Post-score audit of FP32 layer-42 restoration, independent of the model."""

import hashlib
import json
import sys
from io import BytesIO
from pathlib import Path

import numpy as np

C = 11
DIRECT = [0, 3, 4, 5, 6, 8, 9, 10, 12, 13, 14, 16]
REG = "f8adce34a93e9fb9fce1f434be8f0f45103a7369"


def _counts(prefix, mask):
    rows = mask.any(axis=1)
    return {
        prefix + "Components": int(mask.sum()),
        prefix + "Rows": int(rows.sum()),
        prefix + "Pairs": int(rows.reshape(-1, 2).any(axis=1).sum()),
    }


def _step(x, delta, enabled, op):
    out = x.copy(order="C")
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        op(x, delta, out=out, where=enabled[:, None])
    if not np.isfinite(out).all():
        raise ValueError("Nonfinite post-write or withdrawn state")
    return out


def _cycle(before, delta, enabled, stored=None):
    applied = _step(before, delta, enabled, np.add)
    if stored is not None:
        if applied.tobytes() != stored.tobytes():
            raise ValueError("Stored post-write state disagrees with FP32 addition")
        applied = stored
    withdrawn = _step(applied, delta, enabled, np.subtract)
    initial = before.view(np.uint32)
    written = applied.view(np.uint32) != initial
    residual = withdrawn.view(np.uint32) != initial
    bitmap = np.packbits(residual.ravel(), bitorder="little")
    originals = initial[residual]

    def correct(x):
        # Decode from the patch alone. Retain raw bit patterns for signed zero.
        mask = np.unpackbits(bitmap, count=x.size, bitorder="little")
        repaired = x.copy(order="C")
        repaired.view(np.uint32).ravel()[np.flatnonzero(mask)] = originals
        return repaired

    restored = correct(withdrawn)
    again = _step(restored, delta, enabled, np.add)
    reversed_state = correct(_step(again, delta, enabled, np.subtract))
    if (
        before.tobytes() != restored.tobytes()
        or applied.tobytes() != again.tobytes()
        or before.tobytes() != reversed_state.tobytes()
    ):
        raise ArithmeticError("Stored-state correction cycle failed")
    return {
        **_counts("appliedWritten", written),
        **_counts("naiveWithdrawalResidual", residual),
        "signedZeroChanges": int((residual & (before == 0) & (withdrawn == 0)).sum()),
        "maxAbsDrift": float(abs(withdrawn.astype(float) - before).max()),
        "naiveExact": not residual.any(),
        "bitmapBytes": bitmap.nbytes,
        "originalBytes": originals.nbytes,
        "correctionBytes": bitmap.nbytes + originals.nbytes,
        "correctedExact": True,
        "reappliedExact": True,
        "reversedExact": True,
    }


def audit(before, delta, post, amplitude, frozen):
    """Reconcile observed application and both historical accounting conventions."""
    if any(
        type(x) is not np.ndarray
        or x.dtype != np.float32
        or x.ndim != 2
        or not x.size
        or len(x) % 2
        or x.shape != before.shape
        or not np.isfinite(x).all()
        for x in (before, delta, post)
    ):
        raise ValueError("Expected matching finite paired FP32 matrices")
    n, d = before.shape
    if (
        type(amplitude) is not np.ndarray
        or amplitude.shape != (n,)
        or amplitude.dtype != np.float32
        or not np.isfinite(amplitude).all()
        or delta[amplitude == 0].any()
    ):
        raise ValueError("Invalid write amplitude")
    active = amplitude != 0
    nonzero = (delta != 0).any(axis=1)
    actual = _cycle(before, delta, active, post)
    # bridge_detail._cycle updates only nonzero delta rows. The embedded
    # recall_restore.restore instead adds and subtracts on every row, which
    # can even change a signed zero on an inactive row.
    selective = _cycle(before, delta, nonzero)
    full = _cycle(before, delta, np.ones(n, dtype=bool))
    expected = {
        "rows": n,
        "width": d,
        "pairs": n // 2,
        "components": before.size,
        "fullBytes": before.nbytes,
        **_counts("active", delta != 0),
        "appliedWithdrawalErrors": selective["naiveWithdrawalResidualComponents"],
        # The frozen score overwrites only this one key with application count.
        "changedRows": selective["appliedWrittenRows"],
    }
    for unit in ("Rows", "Pairs", "Components"):
        expected["written" + unit] = full["appliedWritten" + unit]
        if unit != "Rows":
            expected["changed" + unit] = full["naiveWithdrawalResidual" + unit]
    for name in (
        "signedZeroChanges",
        "naiveExact",
        "maxAbsDrift",
        "bitmapBytes",
        "originalBytes",
        "correctionBytes",
        "correctedExact",
        "reappliedExact",
        "reversedExact",
    ):
        expected[name] = full[name]
    for key, value in expected.items():
        if frozen.get(key) != value:
            raise ValueError(f"Frozen restoration mismatch in {key}")
    return {
        **actual,
        "rows": n,
        "width": d,
        "amplitudeRows": int(active.sum()),
        "nonzeroDeltaRows": int(nonzero.sum()),
        "frozenChangedRows": frozen["changedRows"],
        "frozenChangedRowsDefinition": "Rows with changed bits on application to nonzero-delta rows.",
        "legacyNonzeroDeltaRowsOnly": selective,
        "legacyAllRows": full,
        "verifiedFrozenFields": sorted(expected),
        "storedPostExact": True,
        "verified": True,
        "scope": "FP32 endpoint states only. No readout, downstream layers, predictions or model training were replayed. Correction bytes exclude the displacement and metadata.",
    }


def _prerequisites(checks, scores, detail, seal):
    hits = scores.get("hits")
    if (
        any(r.get("seal") != seal for r in (checks, scores, detail))
        or checks["flow"]["verified"] is not True
        or scores["direct"] != DIRECT
        or not isinstance(hits, list)
        or len(hits) != 19
        or hits != detail["paired"]["hits"]
        or hits != detail["relative"]["hits"]
        or len(checks["restoration"]) == 0
        or checks["flow"]["arms"][str(C)]["pendingRows"] != scores["remaining"][C]
        or detail["bands"]["overall"]["arms"][str(C)]["hits"] != hits[C]
    ):
        raise ValueError("Complete and verify Flow checks, scores and detail first")


def report(folder, seal):
    folder = Path(folder)
    # Require all three prior stages, matching the original seal, before
    # opening any tensor archive. Record hashes of the reports as provenance.
    previous = {
        key: (folder / (key + ".json")).read_bytes()
        for key in ("checks", "scores", "detail")
    }
    checks, scores, detail = (json.loads(data) for data in previous.values())
    _prerequisites(checks, scores, detail, seal)
    manifest = (folder / "flow.json").read_bytes()
    if hashlib.sha256(manifest).hexdigest() != seal:
        raise ValueError("Unexpected Flow seal")
    meta = json.loads(manifest)
    if (
        meta["registration"] != REG
        or meta["candidate"] != C
        or meta["direct"] != DIRECT
    ):
        raise ValueError("Wrong protocol")
    archive = (folder / "flow.npz").read_bytes()
    if hashlib.sha256(archive).hexdigest() != meta["raw"]:
        raise ValueError("Wrong Flow archive digest")
    with np.load(BytesIO(archive), allow_pickle=False) as source:
        matrices = []
        for key in ("h42", "delta", "post"):
            x = source[key]
            if x.shape != (19, 8, 8, 3072):
                raise ValueError(f"Invalid {key} shape")
            matrices.append(x[C].reshape(64, -1))
        amplitude = source["amplitude"]
        if amplitude.shape != (19, 8, 8):
            raise ValueError("Invalid amplitude shape")
        result = audit(*matrices, amplitude[C].reshape(64), checks["restoration"])
    arm = checks["flow"]["arms"][str(C)]
    if (
        arm["activeRows"] != result["amplitudeRows"]
        or arm["writtenRows"] != result["nonzeroDeltaRows"]
    ):
        raise ValueError("Inconsistent candidate activity")
    return {
        "seal": seal,
        "raw": meta["raw"],
        "candidate": C,
        "reportDigests": {
            key: hashlib.sha256(data).hexdigest() for key, data in previous.items()
        },
        **result,
    }


if __name__ == "__main__":
    folder, seal = sys.argv[1:]
    print(json.dumps(report(folder, seal), sort_keys=True, allow_nan=False))
