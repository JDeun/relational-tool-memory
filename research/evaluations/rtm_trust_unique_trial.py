"""R1381–96. Publish complete predictions before issuing recipient-only target requests."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import rtm_trust_unique_grade as grade
import rtm_trust_unique_model as model
import torch

panel, fit, b, digest = model.panel, model.fit, model.b, model.digest
previous, root = panel.source.trial, panel.root
fresh, repo, verify, sha = panel.fresh, previous.repo, previous.verify, previous.sha
provider = fresh.provider
SEAL = root / "rtm-autoresearch-1381-commitment.json"


def target(v):
    assert v in fresh.VERSIONS
    return root / f"rtm-autoresearch-{v}-unique-outcomes.json.gz"


def files():
    paths = {p for p in previous.files() if p.suffix in (".py", ".safetensors")}
    modules = (
        panel,
        model,
        fresh,
        grade,
        fit,
        fit.qwen,
        fit.qwen.checkpoint,
        fit.data,
        previous,
        panel.compat,
        panel.receipt,
        model.interaction,
        model.parent,
        model.parent.learn,
        model.prior,
        model.parent.prev,
        panel.select,
        panel.select.budget.history,
    )
    paths.update(Path(m.__file__).resolve() for m in modules)
    paths.update(
        p.resolve()
        for p in (
            Path(__file__),
            panel.OBS,
            panel.DIRECT,
            model.PATH,
            panel.plan.OBS,
            panel.plan.PRED,
            panel.plan.source.PATH,
            panel.plan.source.earlier.PATH,
            fit.PATH,
            fit.DIRECT,
            model.interaction.PATH,
            model.parent.learn.PATH,
        )
    )
    return sorted(paths)


def hashes():
    return {str(p.relative_to(repo)): sha(p) for p in files()}


def confirm(model_doc, direct):
    assert (
        model_doc["inputs"] == digest(direct) and model_doc["primary"] == grade.PRIMARY
    )
    assert model_doc["parents"] == {k: digest(v) for k, v in model.frozen().items()}
    assert (
        model_doc["valid"]
        and model_doc["ordinary"] == 0
        and model_doc["shape"] == [6, 248320]
    )
    assert model_doc["revision"] == fit.qwen.checkpoint.REVISION
    networks = {"internal", "interaction", "teacher_interaction"}
    assert set(model_doc["checks"]) == networks
    assert all(
        set(v) == {"off", "empty", "restore", "withdraw"} and max(v.values()) <= 1e-6
        for v in model_doc["checks"].values()
    )
    learned = {k: np.asarray(v) for k, v in model_doc["predictions"].items()}
    base = {
        k: np.stack([q["predictions"][k] for q in direct["entries"]])
        for k in direct["entries"][0]["predictions"]
    }
    assert len(learned) == 17 and len(base) == 18 and len(base | learned) == 35
    assert all(
        p.shape == (16, 16, 64) and p.min() >= 0 and p.max() <= 1
        for p in (base | learned).values()
    )
    x, _ = model.input_table(direct["entries"])
    ids = 1024 * np.arange(16) + x[:, 5].numpy().reshape(16, 1024).argmax(1)
    seen = {k: [] for k in networks}
    for entry in model_doc["hooks"]:
        key = entry["model"]
        seen[key].extend(entry["ids"])
        np.testing.assert_allclose(
            learned[key].ravel()[entry["ids"]], entry["full"], rtol=0, atol=1e-5
        )
        assert entry["error"] <= 1e-5
    for actual in seen.values():
        np.testing.assert_array_equal(actual, ids)
    for k, ref in (("off", "posterior"), ("withdrawn", "ignore")):
        np.testing.assert_allclose(learned[k], base[ref], rtol=0, atol=1e-6)
    return base | learned


def load(create=False):
    if create:
        assert not SEAL.exists() and not any(target(v).exists() for v in fresh.VERSIONS)
    bound = hashes()
    if not create:
        assert json.loads(SEAL.read_text())["files"] == bound
    obs, direct, net = (b.fresh.read(p) for p in (panel.OBS, panel.DIRECT, model.PATH))
    assert obs["checks"] == panel.validate(obs["entries"], direct["entries"])
    assert digest(obs) == direct["observations"]
    arms = confirm(net, direct)
    if create:
        for item, p in zip(obs["entries"], direct["entries"], strict=True):
            v = item["version"]
            assert panel.cohort(v, item["data"]) == p
            print(v, digest(p), flush=True)
    commitment = {
        "run": 1381,
        "newTargets": 16384,
        "primary": grade.PRIMARY,
        "arms": len(arms),
        "checks": obs["checks"],
        "observations": digest(obs),
        "direct": digest(direct),
        "models": digest(net),
        "files": bound,
    }
    if create:
        assert bound == hashes()
        with SEAL.open("x") as f:
            json.dump(commitment, f, indent=2, sort_keys=True)
            f.write("\n")
    assert json.loads(SEAL.read_text()) == commitment
    return obs["entries"], direct["entries"], arms, digest(commitment)


def recipients(item, run):
    v = item["version"]
    scopes = item["data"]["groups"][str(run)]
    lookup = {(s["split"], s["group"]): s for s in scopes}
    rows = []
    for split in provider.SPLITS:
        rows.extend(lookup[split, g] for g, _, _ in panel.layout(v, run, split))
    assert len({s["meta"]["name"] for s in rows}) == len(rows) == 8
    return rows


def decode(item, p, arc, key):
    v = item["version"]
    assert arc["run"] == v == p["version"] and arc["seal"] == key
    assert len(arc["publication"]) == 40 and set(arc["outcomes"]) == {"795", "796"}
    ids, labels, phases = [], [], []
    with fresh.active(v):
        for run in (795, 796):
            provider.select_fixture(run)
            part = arc["outcomes"][str(run)]
            scopes = recipients(item, run)
            assert set(part) == {s["meta"]["name"] for s in scopes}
            for s in scopes:
                meta, split, g = s["meta"], s["split"], s["group"]
                packets = part[meta["name"]]
                ids.extend(x["receipt"]["attempt"] for x in packets)
                labels.append(
                    [
                        provider.verified_outcome(meta, row, z, key, split)
                        for row, z in zip(s["rows"], packets, strict=True)
                    ]
                )
                phase = np.zeros(64, int)
                if run == 795:
                    start, end, _ = provider.excursion(provider.domain(split), g)
                    if v >= 1389:
                        assert (
                            2 <= start <= 7 or 38 <= start <= 43
                        ) and 5 <= end - start <= 15
                    else:
                        assert 4 <= start <= 36 and 8 <= end - start <= 20
                    kind = 2 if provider.faulty_channel(split, g) else 1
                    phase[start:end] = kind
                    phase[end:] = kind + 2
                phases.append(phase)
    assert ids == p["ids"] and np.shape(labels) == (16, 64)
    assert np.bincount(np.max(phases, axis=1), minlength=5).tolist() == [8, 0, 0, 4, 4]
    return np.asarray(labels), np.asarray(phases)


def acquire(key):
    items, forecasts, _, expected = load()
    assert key == expected
    head = verify.publication([SEAL, *files()])
    directory = Path(
        subprocess.check_output(
            ["git", "rev-parse", "--absolute-git-dir"], cwd=repo, text=True
        ).strip()
    )
    for item, p in zip(items, forecasts, strict=True):
        v = item["version"]
        path = target(v)
        if path.exists():
            decode(item, p, b.fresh.read(path), key)
            continue
        with (directory / f"rtm-unique-{v}.started").open("x") as stream:
            stream.write(head + " " + key + "\n")
        out = {}
        with fresh.active(v):
            for run in (795, 796):
                provider.select_fixture(run)
                out[str(run)] = provider.outcomes_for(recipients(item, run), key)
        arc = {"run": v, "seal": key, "publication": head, "outcomes": out}
        decode(item, p, arc, key)
        b.fresh.write(path, arc)
        decode(item, p, b.fresh.read(path), key)
        print(v, sha(path), flush=True)


def report():
    items, forecasts, arms, key = load()
    flags, rows, records, heads = [], [], {}, set()
    for item, p in zip(items, forecasts, strict=True):
        v = item["version"]
        arc = b.fresh.read(target(v))
        rows.append(decode(item, p, arc, key))
        heads.add(arc["publication"])
        records[v] = sha(target(v))
        with fresh.active(v):
            flags.append(list(panel.assigned(v, item["data"], verify=True)))
    assert len(heads) == 1
    head = verify.publication([SEAL, *files()], heads.pop())
    y, phase = map(np.stack, zip(*rows, strict=True))
    match = np.asarray(flags, bool)
    counts = grade.draws()
    panels = {}
    for label, start in (("usual", 0), ("shifted", 8)):
        sl = slice(start, start + 8)
        panels[label] = grade.grade(
            y[sl], match[sl], phase[sl], {k: v[sl] for k, v in arms.items()}, counts
        )
    return {
        "run": 1381,
        "newTargets": 16384,
        "publication": head,
        "commitment": key,
        "targets": records,
        "panels": panels,
        "primary": grade.PRIMARY,
        "pass": all(v["pass"] for v in panels.values()),
        "posteriorPass": all(v["posteriorPass"] for v in panels.values()),
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Validation requires assertions")
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--create", action="store_true")
    group.add_argument("--acquire")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.create:
        print(load(True)[-1])
    elif args.acquire:
        acquire(args.acquire)
    else:
        b.decoder.print_report(report())
