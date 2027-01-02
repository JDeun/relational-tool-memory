"""R775. Cross-host replay checks using the archived model inputs and both numerical traces."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_experience_gate as gate

from rtm_model.revision_evidence import digest


def compare(paths):
    a, b = [gate.b.fresh.read(p) for p in paths]
    src = gate.b.fresh.read(gate.ROOT / "rtm-autoresearch-775-inputs.json.gz")["rows"]
    ref = json.loads((gate.ROOT / "rtm-autoresearch-775-gate.json").read_bytes())
    assert a["labels"] == b["labels"] and len(a["labels"]) == 4096
    assert src == a["regenerated"] and digest(src) == ref["input"]
    assert a["forecasts"].keys() == b["forecasts"].keys() == ref["forecasts"].keys() - {"use", "ignore"}

    def gap(x, y):
        np.testing.assert_allclose(x, y, rtol=0, atol=1e-10)
        return float(np.max(np.abs(np.asarray(x) - np.asarray(y))))

    assert [(r[0], r[2]) for r in src] == [(r[0], r[2]) for r in b["regenerated"]]
    inputs = gap([r[1] for r in src], [r[1] for r in b["regenerated"]])
    observed = np.array(a["labels"][2048:])
    deltas = {}
    for k, v in a["forecasts"].items():
        assert digest(v) == ref["forecasts"][k]
        deltas[k] = gap(v, b["forecasts"][k])
        for cohort in [a, b]:
            assert abs(np.mean((cohort["forecasts"][k] - observed) ** 2) - ref["brier"][k]) < 1e-10
    return {
        "run": 775,
        "labels": 4096,
        "inputsMaxDelta": inputs,
        "forecastMaxDelta": deltas,
        "sources": [gate.b.decoder.sha256_file(f) for f in paths],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("traces", type=Path, nargs=2)
    gate.b.decoder.print_report(compare(p.parse_args().traces))
