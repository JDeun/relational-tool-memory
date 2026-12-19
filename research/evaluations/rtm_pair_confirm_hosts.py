"""Verify equality of categorical fields and bound numerical drift in both host replays."""

import json
from pathlib import Path

from rtm_notice_audit import differences

ROOT = Path("research/results")


def compare(run):
    base = ROOT / f"rtm-autoresearch-{run}"
    report = json.loads(Path(f"{base}-commitment.json").read_bytes())
    mac, gb = [json.loads(Path(f"{base}-score{tag}.json").read_bytes()) for tag in ("", "-gb10")]
    assert mac["commitment"] == gb["commitment"] == report["commitment"]
    deltas = list(differences(mac, gb))
    assert len(deltas) > 0 and max(deltas) <= 1e-12
    return {"floats": len(deltas), "different": sum(d != 0 for d in deltas), "maxAbs": max(deltas)}


if __name__ == "__main__":
    print(json.dumps({str(n): compare(n) for n in (848, 852)}, sort_keys=True, indent=2))
