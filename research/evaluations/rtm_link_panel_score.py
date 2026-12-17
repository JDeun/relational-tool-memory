"""R1192. Verify transfer decisions against the original publication before scoring."""

import argparse
import subprocess
from pathlib import Path

import numpy as np
import rtm_link_panel as study
import torch

panel, test, seal = study.panel, study.test, study.seal
trial = panel.trial


def verify(head, main):
    binding = panel.validate(head, main)
    folder = Path(__file__).resolve().parent
    paths = [
        study.DIRECT,
        study.INTERNAL,
        test.direct.PATH,
        test.data.PATH,
        study.t.old.trial.study.PATH,
    ]
    paths.extend(
        folder / f"rtm_link_{name}.py"
        for name in (
            "internal",
            "direct",
            "score",
            "value",
            "recall",
            "window",
            "allocation",
            "panel",
            "panel_score",
        )
    )

    def git(*a):
        return subprocess.check_output(["git", *a], cwd=trial.repo, text=True).strip()

    record = {}
    for path in paths:
        rel = str(path.resolve().relative_to(trial.repo))
        assert git("rev-parse", f"{head}:{rel}") == git("hash-object", rel)
        record[rel] = seal.sha(path)
    return test.digest({"files": record, "parent": binding})


def compare(direct, internal, y):
    entries = {}
    for a, b in zip(direct, internal, strict=True):
        assert all(a[k] == b[k] for k in ("seed", "slots", "duplicates"))
        truth = np.moveaxis(y[np.array(a["slots"]), 32:], 2, 0)[:, None]
        combined = a["moments"] | b["moments"]
        keep = None
        for name, raw in combined.items():
            p = np.asarray(raw)
            assert p.shape == (32, 4, 2, 4, 16) and np.isfinite(p).all()
            first, second = p[:, :, 0], p[:, :, 1]
            assert (second >= first**2 - 1e-12).all()
            loss = (second - 2 * truth * first + truth**2).mean((0, 2, 3))
            if keep is None:
                keep = loss[0]
            assert (
                abs(loss[0] - keep) < 1e-12
                and abs(0.75 * keep + 0.25 * loss[1] - loss[2]) < 1e-12
            )
            entries.setdefault(name, []).append(loss)
    summary = {}
    for n, rows in entries.items():
        by = np.array(rows)
        assert by.shape == (32, 4)
        keep, full, random, one = by.mean(0)
        gain = float(keep - one)
        fraction = float(gain / (keep - full)) if keep > full else None
        wins = int((by[:, 2] - by[:, 3] > 1e-12).sum())
        summary[n] = {
            "full": float(keep - full),
            "one": gain,
            "random": float(keep - random),
            "fraction": fraction,
            "wins": wins,
            "byOrder": by.tolist(),
        }
    for n, row in summary.items():
        is_model = n.removesuffix("_value") in seal.MODELS
        if not is_model and n != "codebook_value":
            continue
        refs = sorted(direct[0]["moments"]) if is_model else ["no_bit"]
        gap = min(row["one"] - summary[k]["one"] for k in refs)
        ok = (
            row["fraction"] is not None
            and row["fraction"] >= 0.5
            and row["wins"] >= 24
            and gap > 0
        )
        row.update(
            margin=gap,
            efficiency=ok,
            adoption=ok and min(gap, row["one"], row["one"] - row["random"]) >= 0.0005,
        )
    return summary


def report(check=False):
    items, _, main = seal.load()
    if check:
        assert not any(seal.target(v).exists() for v in seal.panel.VERSIONS)
        heads = [trial.publication()]
    else:
        original = trial.report()
        assert original["commitment"] == main
        heads = sorted({v["publication"] for v in original["outcomes"].values()})
    commits = {h: verify(h, main) for h in heads}
    a, b = (test.b.fresh.read(p) for p in (study.DIRECT, study.INTERNAL))
    assert a == study.generate(False) and b == study.generate(True)
    record = {"run": 1192, "main": main, "publication": commits, "newTargets": 0}
    if check:
        return record
    y = np.concatenate(
        [
            trial.decode(
                e["version"], e, test.b.fresh.read(seal.target(e["version"])), main
            )[0]
            for e in items
        ]
    )
    results = {k: compare(v, b["rows"][k], y) for k, v in a["rows"].items()}
    decisions = {
        n: {
            q: all(p[n][q] for p in results.values())
            for q in ("efficiency", "adoption")
        }
        for n in ("codebook_value", *(m + "_value" for m in seal.MODELS))
    }
    return record | {
        "parent": test.digest(original),
        "panels": results,
        "decisions": decisions,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    test.b.decoder.print_report(report(parser.parse_args().verify))
