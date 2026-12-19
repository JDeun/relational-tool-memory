"""Verify the pre-outcome commitment, both host scores and cross-trial uniqueness."""

import json
from pathlib import Path

import rtm_notice_audit as prev
import rtm_pair_trial as run


def check_ids(data):
    ids = {r["query"]["attempt"] for scopes in data["groups"].values() for s in scopes for r in s["rows"]}
    assert len(ids) == 2048
    counts = prev.audit()
    for v in counts["perCollection"]:
        (path,) = prev.ROOT.glob(f"rtm-autoresearch-{v}-*-evidence.json.gz")
        packets = run.b.fresh.read(path)["outcomes"]
        if isinstance(packets, dict):
            packets = [p for rows in packets.values() for p in rows]
        assert ids.isdisjoint({p["receipt"]["attempt"] for p in packets})
    counts["perCollection"][820] = len(ids)
    counts["uniqueTargets"] += len(ids)
    return counts


def audit():
    prefix = prev.ROOT / "rtm-autoresearch-820"
    ref = json.loads(Path(f"{prefix}-forecast-commitment.json").read_bytes())
    arc = run.b.fresh.read(Path(f"{prefix}-pair-evidence.json.gz"))
    sealed = arc["sealed"]
    assert ref["commitment"] == arc["seal"] == run.digest(sealed)
    assert ref["inputs"] == run.digest(sealed["rows"]) and ref["predictions"] == run.digest(sealed["predictions"])
    assert ref["sources"] == sealed["sources"] == run.sources()
    assert ref["attempts"] == sealed["data"]["attempts"]
    with run.pilot.fresh_domains():
        run.outcomes(arc)
    counts = check_ids(sealed["data"])
    mac, gb = [json.loads(Path(f"{prefix}-pair{s}.json").read_bytes()) for s in ("", "-gb10")]
    assert mac["seal"] == gb["seal"] == arc["seal"]
    values = list(prev.differences(mac, gb))
    assert max(values) <= 1e-12
    counts["hostDifferences"][820] = {
        "floats": len(values),
        "different": sum(x > 0 for x in values),
        "maxAbs": max(values),
    }
    return counts


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2, sort_keys=True))
