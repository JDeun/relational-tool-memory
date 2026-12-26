"""Check published prediction commitments, unique signed request IDs and host differences."""

import argparse
import gzip
import json
from pathlib import Path

from rtm_model.revision_evidence import digest

ROOT = Path("research/results")


def differences(a, b):
    assert type(a) is type(b)
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for k, v in a.items():
            yield from differences(v, b[k])
    elif isinstance(a, list):
        for x, y in zip(a, b, strict=True):
            yield from differences(x, y)
    elif isinstance(a, float):
        yield abs(a - b)
    else:
        assert a == b


def cross_host(run, arc):
    prefix = ROOT / f"rtm-autoresearch-{run}"
    ref = json.loads(Path(f"{prefix}-forecast-commitment.json").read_bytes())
    assert ref["commitment"] == arc["seal"] == digest(arc["sealed"])
    assert ref["attempts"] == arc["sealed"]["data"]["attempts"]
    assert ref["predictions"] == arc["sealed"]["predictions"]
    mac, gb10 = [json.loads(Path(f"{prefix}-notice{s}.json").read_bytes()) for s in ("", "-gb10")]
    assert arc["seal"] == mac["seal"] == gb10["seal"]
    values = list(differences(mac, gb10))
    assert all(v <= 1e-12 for v in values)
    return {"floats": len(values), "different": sum(v > 0 for v in values), "maxAbs": max(values)}


def audit(through=806):
    ids = set()
    counts = {}
    hosts = {}
    for run in (736, 741, 747, 756, 772, 780, 795, 803, 806):
        if run > through:
            break
        (path,) = ROOT.glob(f"rtm-autoresearch-{run}-*-evidence.json.gz")
        with gzip.open(path, "rt") as f:
            arc = json.load(f)
        rows = arc["outcomes"]
        packets = rows if isinstance(rows, list) else [x for values in rows.values() for x in values]
        attempts = {p["receipt"]["attempt"] for p in packets}
        assert len(attempts) == len(packets) == (256 if run == 772 else 2048)
        assert not attempts.intersection(ids)
        ids.update(attempts)
        counts[run] = len(attempts)
        if run in (795, 803, 806):
            hosts[run] = cross_host(run, arc)
    return {"uniqueTargets": len(ids), "perCollection": counts, "hostDifferences": hosts}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--through", type=int, choices=(795, 803, 806), default=806)
    print(json.dumps(audit(parser.parse_args().through), sort_keys=True, indent=2))
