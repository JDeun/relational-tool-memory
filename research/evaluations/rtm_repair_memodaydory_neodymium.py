"""NEODYMIUM. Correct a reference observation in an already stored bank of writes."""

import json
import sys
from pathlib import Path

import rtm_repair_memodaydory_astatine as ast
import rtm_repair_memodaydory_tantalum as ta
import torch

DT = ta.DT
TOL = 1e-10


def difference(a, b):
    return float((a - b).abs().max())


def changed(a, b):
    return (a.ne(b) if a.dtype == torch.bool else (a - b).abs() > TOL).sum(0).tolist()


@torch.no_grad()
def inspect(seed, weights, n=512, old=5, m=7):
    obs, _, _ = ta.br.generate(seed + 200, n, old, m)
    f = ta.tb.frame(ta.tb.t.make(seed), 4)
    ledger = ast.Ledger(obs, old, m, weights[:42].view(7, 6))
    ptr = ledger.delta.data_ptr()
    source = old + 2 + m
    alias = ledger.copy(source)
    base = ledger.delta.clone()
    assert torch.equal(ledger.resolve(alias), obs[:, source])
    assert torch.equal(base, ledger.delta)
    stages = []
    stored = []
    for stage in ("original", "correct", "undo", "redo"):
        if stage == "correct":
            ledger.flip(alias)
        if stage == "undo":
            ledger.undo()
        if stage == "redo":
            ledger.redo()
        expected = obs.clone()
        if stage in ("correct", "redo"):
            expected[:, source].neg_()
        if not (
            torch.equal(ledger.obs, expected)
            and torch.equal(ledger.resolve(alias), expected[:, source])
            and ptr == ledger.delta.data_ptr()
            and torch.equal(ledger.original, obs)
        ):
            raise ArithmeticError("lost observation or replaced write bank")
        delta = ledger.delta
        output = ta.tb.predict(f, delta)
        score = ta.head(output, weights)
        x = ta.br.features(expected, old, m)
        rebuilt = ta.writes(x, weights)
        full = ta.tb.predict(f, rebuilt)
        full_score = ta.head(full, weights)
        state = (delta.clone(), output.clone(), score.clone())
        if len(stored) < 2:
            stored.append(state)
        ref = stored[int(stage in ("correct", "redo"))]
        errors = {
            "features": difference(ledger.terms, x),
            "write": difference(delta, rebuilt),
            "hidden": difference(output, full),
            "score": difference(score, full_score),
            "restored": max(difference(a, b) for a, b in zip(state, ref, strict=True)),
            "unrelated": max(
                difference(a[:, 3], b[:, 3])
                for a, b in zip(state, stored[0], strict=True)
            ),
        }
        bits = score >= 0
        if (
            not all(v <= TOL for v in errors.values())
            or not torch.equal(bits, ref[2] >= 0)
            or not torch.equal(bits, full_score >= 0)
        ):
            raise ArithmeticError("partial repair diverged")
        stages.append(
            {
                "stage": stage,
                "errors": errors,
                "bits": changed(bits, stored[0][2] >= 0),
                "scores": changed(score, stored[0][2]),
                "write_rows": changed(
                    (delta - base).abs().amax(-1), torch.zeros_like(score)
                ),
            }
        )
    return {"seed": seed, "test": seed + 200, "rows": n, "stages": stages}


if __name__ == "__main__":
    ta.tb.t.setup()
    models = json.loads(Path(sys.argv[1]).read_text())
    assert [row["seed"] for row in models] == list(ta.SEEDS)
    result = [
        inspect(row["seed"], torch.tensor(row["models"]["site4"]["weights"], dtype=DT))
        for row in models
    ]
    print(json.dumps(result, sort_keys=True, allow_nan=False))
