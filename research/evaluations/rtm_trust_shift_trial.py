"""R1412–1443. Freeze all paired predictions before requesting any target."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import rtm_trust_shift_grade as grade
import rtm_trust_shift_model as model
import torch

panel, train, b, digest = model.panel, model.train, model.b, model.digest
previous, layout, fresh = panel.trial, panel.layout, panel.fresh
repo, verify, sha, root = previous.repo, previous.verify, previous.sha, previous.root
provider = fresh.provider
SEAL = root / "rtm-autoresearch-1412-commitment.json"


def target(v):
    assert v in fresh.VERSIONS
    return root / f"rtm-autoresearch-{v}-shift-outcomes.json.gz"


def files():
    paths = {p for p in previous.files() if p.suffix in (".py", ".safetensors")}
    modules = (
        previous,
        previous.grade,
        previous.model,
        previous.panel,
        previous.fresh,
        verify,
        panel,
        layout,
        fresh,
        fresh.old,
        fresh.rep,
        provider,
        panel.pool,
        panel.pool.sensitivity,
        grade,
        model,
        train,
        model.math,
        model.adapter,
        model.adapter.precision,
    )
    paths.update(Path(m.__file__).resolve() for m in modules)
    paths.update(
        p.resolve()
        for p in (
            Path(__file__),
            previous.SEAL,
            previous.panel.OBS,
            previous.panel.DIRECT,
            train.fit.data.PATH,
            panel.OBS,
            panel.INPUT,
            train.PATH,
            model.PATH,
        )
    )
    return sorted(paths)


def hashes():
    return {str(p.relative_to(repo)): sha(p) for p in files()}


def confirm(doc, net):
    assert doc["run"] == net["run"] == 1412
    assert (
        net["inputs"] == digest(doc)
        and net["primary"] == grade.PRIMARY == model.PRIMARY
    )
    cfg, params = model.weights()
    assert net["training"] == model.LOCK and cfg["training"] == train.fit.LOCK
    assert cfg["revision"] == train.fit.qwen.checkpoint.REVISION
    assert all(w.shape == (8, 8) and w.isfinite().all() for w in params.values())
    assert net["valid"] and net["ordinary"] == 0 and net["shape"] == [6, 248320]
    assert (
        set(net["checks"]) == {"off", "restore", "withdraw", "empty"}
        and max(net["checks"].values()) <= 1e-6
    )
    baseline, meta, x = model.features(doc)
    assert meta == net["estimates"]
    arms = {k: np.asarray(v) for k, v in net["predictions"].items()}
    assert len(arms) == 38 and set(arms) == set(baseline) | set(train.KINDS) | {
        "episode",
        "relation",
        "off",
        "withdrawn",
    }
    assert all(
        v.shape == model.SHAPE and v.min() >= 0 and v.max() <= 1 for v in arms.values()
    )
    for k, z in baseline.items():
        np.testing.assert_array_equal(arms[k], z)
    for k, ref in (("off", "joint"), ("withdrawn", "ignore")):
        np.testing.assert_allclose(arms[k], arms[ref], rtol=0, atol=1e-6)
    h = net["hook"]
    ids = 512 * np.arange(32) + x[:, 5].numpy().reshape(32, 512).argmax(1)
    np.testing.assert_array_equal(h["ids"], ids)
    assert h["error"] <= 1e-5
    np.testing.assert_allclose(
        arms[grade.PRIMARY].ravel()[ids], h["full"], atol=1e-5, rtol=0
    )
    return arms


def load(create=False):
    if create:
        assert not SEAL.exists() and not any(target(v).exists() for v in fresh.VERSIONS)
    bound = hashes()
    if not create:
        assert json.loads(SEAL.read_text())["files"] == bound
    obs, doc, net = (b.fresh.read(p) for p in (panel.OBS, panel.INPUT, model.PATH))
    assert obs["run"] == 1412 and digest(obs) == doc["observations"]
    history, checks = panel.validate(obs["entries"], doc["entries"])
    assert history == doc["history"] and checks == obs["checks"]
    arms = confirm(doc, net)
    if create:
        for item, p in zip(obs["entries"], doc["entries"], strict=True):
            v = item["version"]
            assert panel.cohort(v, item["data"]) == p
            print(v, digest(p), flush=True)
    commitment = {
        "run": 1412,
        "newTargets": 16384,
        "primary": grade.PRIMARY,
        "arms": sorted(arms),
        "checks": checks,
        "observations": digest(obs),
        "inputs": digest(doc),
        "predictions": digest(net),
        "files": bound,
        "bounds": grade.possible(arms),
    }
    if create:
        assert hashes() == bound
        with SEAL.open("x") as f:
            json.dump(commitment, f, indent=2, sort_keys=True)
            f.write("\n")
    assert json.loads(SEAL.read_text()) == commitment
    return obs["entries"], doc["entries"], arms, digest(commitment)


def recipients(item, run):
    v = item["version"]
    scopes = item["data"]["groups"][str(run)]
    lookup = {(s["split"], s["group"]): s for s in scopes}
    rows = []
    for split in provider.SPLITS:
        rows.extend(
            lookup[split, g] for g, _, _ in layout.layout(v, run, split, "target")
        )
    assert len({s["meta"]["name"] for s in rows}) == len(rows) == 4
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
                    if v >= 1428:
                        assert (
                            2 <= start <= 7 or 38 <= start <= 43
                        ) and 5 <= end - start <= 15
                    else:
                        assert 4 <= start <= 36 and 8 <= end - start <= 20
                    kind = 2 if provider.faulty_channel(split, g) else 1
                    phase[start:end] = kind
                    phase[end:] = kind + 2
                phases.append(phase)
    assert ids == p["target"]["attempts"] and np.shape(labels) == (8, 64)
    assert np.bincount(np.max(phases, axis=1), minlength=5).tolist() == [4, 0, 0, 2, 2]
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
            existing = b.fresh.read(path)
            assert existing["publication"] == head
            decode(item, p, existing, key)
            continue
        with (directory / f"rtm-shift-{v}.started").open("x") as stream:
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
    same = []
    ref = []
    for item, p in zip(items, forecasts, strict=True):
        v = item["version"]
        arc = b.fresh.read(target(v))
        rows.append(decode(item, p, arc, key))
        heads.add(arc["publication"])
        records[v] = sha(target(v))
        with fresh.active(v):
            flags.append(list(layout.assigned(v, item["data"], "target", verify=True)))
        _, past, current = layout.rates(v)
        same.append(past == current)
        t = p["target"]
        ref.append(model.math.mix(t["odds"], t["force"], t["ignore"], current / 8)[0])
    assert len(heads) == 1
    head = verify.publication([SEAL, *files()], heads.pop())
    y, phase = map(np.stack, zip(*rows, strict=True))
    match = np.asarray(flags, bool)
    counts = grade.prior.draws()
    panels = {}
    for label, sl in grade.ERAS.items():
        panels[label] = grade.grade(
            y[sl],
            match[sl],
            phase[sl],
            np.asarray(same)[sl],
            {k: v[sl] for k, v in arms.items()},
            np.stack(ref)[sl],
            counts,
        )
    return {
        "run": 1412,
        "newTargets": 16384,
        "publication": head,
        "commitment": key,
        "targets": records,
        "panels": panels,
        "primary": grade.PRIMARY,
        **{
            k: all(v[k] for v in panels.values())
            for k in ("pass", "jointPass", "historyAdds")
        },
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
