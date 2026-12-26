"""Compare equally parameterized residual corrections for direct and internal predictions."""

import json
from itertools import product
from pathlib import Path

import rtm_decoder_trial as decoder
import rtm_hidden_fidelity as ridge
import rtm_product_revision_prospective as trial
import torch

from rtm_model.revision_evidence import digest


def pair(first):
    prefix = Path(f"research/results/rtm-autoresearch-{first}")
    archive = decoder.fresh.read(Path(f"{prefix}-decoder-evidence.json.gz"))
    sealed = archive["sealed"]
    seal = archive["seal"]
    assert digest(sealed) == seal == json.loads(Path(f"{prefix}-forecast-commitment.json").read_bytes())["commitment"]
    data = sealed["data"]
    proof = sealed["proof"]
    rows = decoder.stream.inputs(data["cases"])
    assert digest(rows) == proof["inputs"]
    contexts = torch.tensor([row[0] for row in rows])
    masses = torch.tensor([row[1] for row in rows], dtype=torch.float64)
    raw = (
        torch.tensor(proof["states"], dtype=torch.float64)
        - torch.tensor(proof["baseline"], dtype=torch.float64)[contexts]
    )
    internal = torch.tensor(decoder.decode(rows, proof), dtype=torch.float64)
    labels = []
    for run in (first, first + 1):
        trial.select_fixture(run)
        for scope in data["groups"][str(run)]:
            meta = scope["meta"]
            for row, packet in zip(scope["rows"], archive["outcomes"][meta["name"]], strict=True):
                assert row["query"]["attempt"] == data["cases"][len(labels)]["attempt"]
                labels.append(trial.verified_outcome(meta, row, packet, seal, scope["split"]))
    assert len(labels) == 2048 and masses.shape == raw.shape == (2048, 16)
    return {
        "internal": internal,
        "direct": masses[:, 1::2].sum(1),
        "directX": masses,
        "internalX": raw,
        "ctx": contexts,
        "labels": torch.tensor(labels, dtype=torch.float64),
        "novel": torch.tensor([c["novel"] for c in data["cases"]]),
    }


def correct(data, key, train, test, form, strength):
    assert not (train & test).any()
    predicted = torch.full_like(data["labels"], float("nan"))
    for ctx in range(4):
        subset = data["ctx"] == ctx
        mask = train & subset
        held = test & subset
        residual = data["labels"][mask] - data[key][mask]
        x = data[key + "X"]
        center, scale, coeff, intercept = ridge.fit(x[mask], residual, form, strength)
        values = (ridge.vectors(x[held], form) - center) / scale
        change = values @ coeff + intercept / (1 + strength)
        predicted[held] = (data[key][held] + change).clamp(0, 1)
    assert torch.isfinite(predicted[test]).all()
    return predicted[test]


def study():
    pairs = [pair(first) for first in (701, 705, 711, 713, 718, 720)]
    data = {k: torch.cat([p[k] for p in pairs]) for k in pairs[0]}
    blocks = torch.arange(len(data["ctx"])) // 2048
    development = blocks < 4
    held = ~development
    labels = data["labels"]
    old = {k: data[k][held] for k in ("internal", "direct")}
    grid = list(product(("linear", "quadratic"), (0.1, 1, 10, 100)))
    tables = {}
    forecasts = dict(old)
    for k in old:
        scores = {}
        for form, strength in grid:
            errors = []
            for i in range(4):
                test = blocks == i
                y = correct(data, k, development & ~test, test, form, strength)
                errors.append((y - labels[test]).square())
            scores[(form, strength)] = float(torch.cat(errors).mean())
        chosen = min(grid, key=scores.get)
        forecasts[k + "Fit"] = correct(data, k, development, held, *chosen)
        tables[k] = {
            "chosen": list(chosen),
            "candidates": {str(p): v for p, v in scores.items()},
            "base": float((data[k][development] - labels[development]).square().mean()),
        }
    # Supplemental control with the exact same feature count and regularization.
    forecasts["directMatched"] = correct(data, "direct", development, held, *tables["internal"]["chosen"])
    losses = {k: (p - labels[held]).square().reshape(4, 1024) for k, p in forecasts.items()}
    reports = {}
    for i in range(4):
        novel = data["novel"][held].reshape(4, 1024)[i].numpy()
        reports[str(718 + i)] = {
            "brier": {k: float(v[i].mean()) for k, v in losses.items()},
            "gains": {
                k: decoder.one.comparison((v[i] - losses["internalFit"][i]).numpy(), novel)
                for k, v in losses.items()
                if k != "internalFit"
            },
        }
    gains = losses["internal"] - losses["internalFit"]
    return {
        "run": 724,
        "trainingCases": 8192,
        "replayCases": 4096,
        "development": tables,
        "reports": reports,
        "meanLoss": {k: float(v.mean()) for k, v in losses.items()},
        "readoutPass": bool(gains[::2].mean() > 0 and gains[1::2].mean() > 0),
        "internalPass": all(v["gains"][k]["pass"] for v in reports.values() for k in ("direct", "directFit")),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    decoder.print_report(study())
