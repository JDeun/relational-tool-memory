"""R1275–82. Issue a single signed target per frozen request after publication."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import rtm_trust_panel_seal as seal
import rtm_trust_relevance_score as registered
import torch

panel, score, b = seal.panel, seal.score, seal.b
provider, fresh = panel.provider, seal.trial.fresh
repo = Path(__file__).resolve().parents[2]


def publication():
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=repo, text=True).strip()

    head = git("rev-parse", "HEAD")
    ref = "refs/heads/research/rtm-cross-backbone-evaluation"
    assert (
        git("remote", "get-url", "origin")
        == "https://github.com/JDeun/relational-tool-memory.git"
    )
    assert git("ls-remote", "origin", ref).split() == [head, ref]
    for path in [seal.SEAL, *seal.paths()]:
        rel = str(path.resolve().relative_to(repo))
        assert git("rev-parse", f"{head}:{rel}") == git("hash-object", rel)
    return head


def decode(v, item, arc, key):
    assert arc["run"] == v == item["version"] and arc["seal"] == key
    assert len(arc["publication"]) == 40 and set(arc["outcomes"]) == {"795", "796"}
    ids, labels, phases = [], [], []
    with fresh.active(v):
        for run in (795, 796):
            provider.select_fixture(run)
            part = arc["outcomes"][str(run)]
            assert len(part) == 16
            for group in item["data"]["groups"][str(run)]:
                meta = group["meta"]
                packets = part[meta["name"]]
                split, g = group["split"], group["group"]
                ids.extend(p["receipt"]["attempt"] for p in packets)
                labels.append(
                    [
                        provider.verified_outcome(meta, row, p, key, split)
                        for row, p in zip(group["rows"], packets, strict=True)
                    ]
                )
                phase = np.zeros(64, int)
                if run == 795:
                    start, end, _ = provider.excursion(provider.domain(split), g)
                    if v >= 1279:
                        assert (
                            2 <= start <= 7 or 38 <= start <= 43
                        ) and 5 <= end - start <= 15
                    else:
                        assert 4 <= start <= 36 and 8 <= end - start <= 20
                    kind = 2 if provider.faulty_channel(split, g) else 1
                    phase[start:end] = kind
                    phase[end:] = kind + 2
                phases.append(phase)
    assert ids == panel.attempts(item) and np.shape(labels) == (32, 64)
    return np.asarray(labels), np.array(phases)


def acquire(key):
    items, _, expected = seal.load()
    assert key == expected
    head = publication()
    for item in items:
        v = item["version"]
        path = seal.target(v)
        if path.exists():
            decode(v, item, b.fresh.read(path), key)
            continue
        marker = (
            Path(
                subprocess.check_output(
                    ["git", "rev-parse", "--absolute-git-dir"], cwd=repo, text=True
                ).strip()
            )
            / f"rtm-relevance-{v}.started"
        )
        with marker.open("x") as stream:
            stream.write(head + " " + key + "\n")
        observed = {}
        with fresh.active(v):
            for run in (795, 796):
                provider.select_fixture(run)
                observed[str(run)] = provider.outcomes_for(
                    item["data"]["groups"][str(run)], key
                )
        arc = {"run": v, "seal": key, "publication": head, "outcomes": observed}
        b.fresh.write(path, arc)
        decode(v, item, arc, key)
        print(v, seal.sha(path), flush=True)


def diagnostics(panels):
    out = {}
    for kind, keep in (("block", "partial"), ("random", "random_all")):
        rows = panels["shifted"]
        direct = rows["direct"]
        summary = registered.grade(
            direct[kind + "_learn_off"], direct[keep + "_off"], direct["reset_off"]
        )
        if kind == "random":
            summary["pass"] = bool(
                summary["keepGain"] < 0 and summary["gain"] >= 0.5 * summary["keepGain"]
            )
        out[kind] = {
            "off": summary,
            **{
                m: r["half"] for m, r in rows["rows"][kind + "_learn"]["models"].items()
            },
        }
    return out


def report():
    items, (models, arrays), key = seal.load()
    raw, arms, prior, stats = arrays
    outcomes = []
    records = {}
    for item in items:
        v = item["version"]
        path = seal.target(v)
        arc = b.fresh.read(path)
        outcomes.append(decode(v, item, arc, key))
        records[str(v)] = {"publication": arc["publication"], "sha256": seal.sha(path)}
    for head in {r["publication"] for r in records.values()}:
        assert all(c in "0123456789abcdef" for c in head)
        for p in [seal.SEAL, *seal.paths()]:
            rel = str(p.resolve().relative_to(repo))
            assert subprocess.check_output(
                ["git", "rev-parse", f"{head}:{rel}"], cwd=repo
            ) == subprocess.check_output(["git", "hash-object", rel], cwd=repo)
    counts = score.draws()
    panels = {}
    for name, i in (("usual", 0), ("shifted", 4)):
        sl = slice(i, i + 4)
        y, phase = map(np.stack, zip(*outcomes[sl], strict=True))
        assert np.isin(y, [0, 1]).all() and phase.shape == y.shape == (4, 32, 64)
        assert (phase[:, 16:] == 0).all() and (phase[:, :16] > 0).any(-1).all()
        panels[name] = registered.panel(
            items[sl], y, phase, raw, arms, prior, stats, sl, counts
        )
    decisions = {
        m: models[m]["valid"]
        and all(
            p["rows"][n + "_learn"]["models"][m]["pass"]
            for n in ("block", "random")
            for p in panels.values()
        )
        for m in seal.MODELS
    }
    half = diagnostics(panels)
    beliefs = {k: float(np.mean(v["final"])) for k, v in stats.items() if "final" in v}
    return {
        "run": 1275,
        "commitment": key,
        "targets": 16384,
        "outcomes": records,
        "panels": panels,
        "models": models,
        "criteria": decisions,
        "primary": "olmo-1b",
        "finalBeliefs": beliefs,
        "higherWhenRelated": beliefs["block_learn"] > beliefs["random_learn"],
        "half": half,
        "halfDiagnostic": all(
            v[m]["pass"] for m in ("off", "olmo-1b") for v in half.values()
        ),
        "pass": all(decisions.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--acquire")
    args = parser.parse_args()
    if args.acquire:
        acquire(args.acquire)
    else:
        print(json.dumps(report(), indent=2, sort_keys=True, allow_nan=False))
