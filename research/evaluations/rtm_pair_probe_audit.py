"""R825–826. Bind the separate action commitment and compare both replay hosts."""

import json
from pathlib import Path

import rtm_pair_audit as prior
import rtm_pair_probe_trial as run


def audit():
    prefix = run.fit.ROOT / "rtm-autoresearch-825"
    ref = json.loads(Path(f"{prefix}-forecast-commitment.json").read_bytes())
    arc = run.b.fresh.read(Path(f"{prefix}-probe-evidence.json.gz"))
    s = arc["sealed"]
    assert ref["commitment"] == arc["seal"] == run.digest(s)
    assert ref["actions"] == run.digest(s["actions"])
    assert ref["inputs"] == run.digest(s["rows"]) and ref["predictions"] == run.digest(s["predictions"])
    assert ref["sources"] == s["sources"] == run.sources()
    assert ref["attempts"] == s["data"]["attempts"]
    with run.probe.fresh_domains():
        run.run.outcomes(arc)
    counts = prior.audit()
    ids = {r["receipt"]["attempt"] for row in arc["outcomes"].values() for r in row}
    assert len(ids) == 2048
    for v in counts["perCollection"]:
        (path,) = run.fit.ROOT.glob(f"rtm-autoresearch-{v}-*-evidence.json.gz")
        other = run.b.fresh.read(path)["outcomes"]
        if isinstance(other, dict):
            other = [r for row in other.values() for r in row]
        assert ids.isdisjoint({p["receipt"]["attempt"] for p in other})
    counts["perCollection"][825] = len(ids)
    counts["uniqueTargets"] += len(ids)
    mac, gb = [json.loads(Path(f"{prefix}-probe{sfx}.json").read_bytes()) for sfx in ("", "-gb10")]
    assert mac["seal"] == gb["seal"] == arc["seal"]
    values = list(prior.prev.differences(mac, gb))
    assert max(values) <= 1e-12
    counts["hostDifferences"][825] = {
        "floats": len(values),
        "different": sum(x > 0 for x in values),
        "maxAbs": max(values),
    }
    return counts


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2, sort_keys=True))
