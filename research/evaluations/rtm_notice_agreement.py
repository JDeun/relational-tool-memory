"""R802. Use greater past influence only when current peer evidence concurs."""

import json

import rtm_notice_peers as peers
import torch


def evaluate(data):
    previous = json.loads((peers.bound.ROOT / "rtm-autoresearch-801-tempered.json").read_bytes())
    result = peers.audit(*data, tempered=True, conditional=True)
    assert previous["source"] == result["source"]
    for k, row in result["scenarios"].items():
        old = previous["scenarios"][k]
        for a, b in [(old, row)] + ([(old["first"], row["first"])] if "first" in row else []):
            for name, v in a["brier"].items():
                assert abs(b["brier"]["quarter" if name == "both" else name] - v) < 1e-12
    return result


if __name__ == "__main__":
    torch.set_num_threads(1)
    peers.bound.b.decoder.print_report(evaluate(peers.bound.read()))
