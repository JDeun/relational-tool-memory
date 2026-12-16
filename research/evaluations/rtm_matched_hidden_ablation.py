"""Replay every R699 decoder trial with the same decoder on memory-off hidden states."""

import json
from pathlib import Path
from statistics import fmean

import numpy as np
import rtm_decoder_trial as trial
import torch
from safetensors.torch import load_file

from rtm_model.revision_evidence import digest


def evaluate(first):
    base = Path(f"research/results/rtm-autoresearch-{first}")
    archive = trial.fresh.read(Path(f"{base}-decoder-evidence.json.gz"))
    registration = json.loads(Path(f"{base}-forecast-commitment.json").read_bytes())
    sealed = archive["sealed"]
    assert digest(sealed) == archive["seal"] == registration["commitment"]
    cases = sealed["data"]["cases"]
    proof = sealed["proof"]
    rows = trial.stream.inputs(cases)
    assert proof["inputs"] == digest(rows)
    active = np.asarray(trial.decode(rows, proof))
    np.testing.assert_allclose(active, proof["on"], atol=1e-10, rtol=0)
    contexts = torch.tensor([c["ctx"] for c in cases])
    anchors = torch.tensor(proof["baseline"], dtype=torch.float64)[contexts]
    off = trial.decoder.apply(anchors - anchors, contexts, load_file(trial.DECODER))
    predictions = {
        "active": active,
        "offMatched": off,
        "offLogit": np.asarray(proof["off"]),
        "context": np.array([sealed["means"][c["ctx"]] for c in cases]),
        "direct": np.asarray([sum(c["memory"][1::2]) for c in cases]),
    }
    results = {}
    for i, run in enumerate((first, first + 1)):
        trial.trial.select_fixture(run)
        scopes = sealed["data"]["groups"][str(run)]
        chunk = slice(i * 1024, (i + 1) * 1024)
        labels = []
        for scope in scopes:
            meta = scope["meta"]
            for row, packet in zip(scope["rows"], archive["outcomes"][meta["name"]], strict=True):
                assert row["query"]["attempt"] == cases[1024 * i + len(labels)]["attempt"]
                labels.append(trial.trial.verified_outcome(meta, row, packet, archive["seal"], scope["split"]))
        assert len(labels) == 1024
        losses = {key: (values[chunk] - labels) ** 2 for key, values in predictions.items()}
        novel = np.asarray([c["novel"] for c in cases[chunk]])
        results[str(run)] = {
            "brier": {k: float(v.mean()) for k, v in losses.items()},
            "gains": {
                key: trial.one.comparison(values - losses["active"], novel)
                for key, values in losses.items()
                if key != "active"
            },
        }
    return results, [float(off[contexts.numpy() == k][0]) for k in range(4)]


def main():
    torch.set_num_threads(1)
    scores = {}
    anchors = []
    for first in (701, 705, 711, 713, 718, 720):
        group, values = evaluate(first)
        scores.update(group)
        anchors.append(values)
    assert len(scores) == 12 and all(values == anchors[0] for values in anchors)
    summary = {
        k: {
            "meanGain": fmean(row["gains"][k]["gain"] for row in scores.values()),
            "passCount": sum(row["gains"][k]["pass"] for row in scores.values()),
        }
        for k in ("offMatched", "context", "direct", "offLogit")
    }
    trial.print_report(
        {
            "run": 723,
            "cases": 12288,
            "offPredictions": anchors[0],
            "results": scores,
            "summary": summary,
            "matchedPass": all(summary[k]["passCount"] == 12 for k in ("offMatched", "context")),
            "directPass": summary["direct"]["passCount"] == 12,
        }
    )


if __name__ == "__main__":
    main()
