"""Reconcile the shared R932 receipts with the full longitudinal count."""

import json

import rtm_record_return_transfer_score as follow
import torch

audit, b, digest = follow.audit, follow.b, follow.digest
plan = follow.study.plan
RUNS = (932, 991, 999, 1003, 1017)


def report():
    reports = {
        k: json.loads((audit.root / f"rtm-autoresearch-{k}-transfer.json").read_bytes())
        for k in RUNS
    }
    doc, _, key = audit.verified()
    old = audit.inputs.historical()
    counts = [len(old)]
    for source in (plan.paths.archive, plan.archive):
        record = b.fresh.read(source)
        ids = follow.study.ids(record["entries"])
        assert (
            len(ids) == len(set(ids)) == 16384 and digest(sorted(ids)) == record["ids"]
        )
        assert old.isdisjoint(ids)
        old.update(ids)
        counts.append(len(old))
    hashes, attempts, heads = {}, [], set()
    for v in audit.versions:
        path = audit.target(v)
        raw = b.fresh.read(path)
        _, _, ids = audit.decode(v, doc["entries"][str(v)], raw, key)
        attempts.extend(ids)
        hashes[str(v)] = b.decoder.sha256_file(path)
        heads.add(raw["publication"])
    assert len(heads) == 1 and len(set(attempts)) == len(attempts) == 8192
    assert digest(sorted(attempts)) == doc["attemptDigest"] and old.isdisjoint(attempts)
    old.update(attempts)
    counts.append(len(old))
    assert counts == [53504, 69888, 86272, 94464]
    assert (
        reports[932]["commitment"]
        == reports[991]["seal"]
        == reports[999]["source"]
        == reports[1003]["source"]
        == reports[1017]["source"]
        == key
    )
    assert all(s["outcomes"] == hashes for s in reports.values())
    assert sum(z["newTargets"] for z in reports.values()) == 8192
    assert reports[1017]["heldTargets"] == 4096 and reports[932]["totalUnique"] == 61696
    return {
        "runs": list(RUNS),
        "shared": hashes,
        "publication": heads.pop(),
        "priorUnique": counts[-2],
        "newTargets": 8192,
        "totalUnique": counts[-1],
        "allAttempts": digest(sorted(old)),
        "newAttempts": doc["attemptDigest"],
        "legacySubset": reports[932]["totalUnique"],
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report())
