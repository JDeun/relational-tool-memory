"""R801. Reduce the contribution of historical odds in the presence of peer evidence."""

import json

import rtm_notice_peers as peers
import torch


def evaluate(data):
    previous = json.loads((peers.bound.ROOT / "rtm-autoresearch-800-peers.json").read_bytes())
    original = peers.audit(*data)
    assert all(original[k] == v for k, v in previous.items() if k != "scenarios")
    for k, row in original["scenarios"].items():
        assert row["pass"] == previous["scenarios"][k]["pass"]
    result = peers.audit(*data, tempered=True)
    for k, row in result["scenarios"].items():
        old = previous["scenarios"][k]
        for before, after in [(old, row)] + ([(old["first"], row["first"])] if "first" in row else []):
            assert all(
                abs(v - after["brier"]["full" if name == "both" else name]) < 1e-12
                for name, v in before["brier"].items()
            )
    return result


if __name__ == "__main__":
    torch.set_num_threads(1)
    peers.bound.b.decoder.print_report(evaluate(peers.bound.read()))
