"""R1468–83 and R1485–86. Freeze both experiments, including audit-only arms, before scoring."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import rtm_trust_one_receipt_score as prior
import rtm_trust_receipt_extend as extra
import rtm_trust_shift_trial as history
import torch

main, trial, b, digest = extra.main, prior.trial, prior.b, prior.digest
data, stage, plan = main.data, prior.stage, prior.plan
fresh, root, sha = data.fresh, trial.root, trial.sha
provider = fresh.provider
verify = trial.verify
ANS = root / "rtm-autoresearch-1468-verified.json.gz"
SEAL = root / "rtm-autoresearch-1468-commitment.json"


def target(v):
    assert v in fresh.VERSIONS
    return root / f"rtm-autoresearch-{v}-receipt-outcomes.json.gz"


def files():
    paths = {p for p in history.files() if p.suffix in (".py", ".safetensors")}
    paths.update(
        Path(m.__file__).resolve()
        for m in (
            prior,
            stage,
            main,
            data,
            fresh,
            fresh.original,
            extra,
            extra.learner,
            extra.learner.limit,
            plan,
            plan.fit,
            plan.fit.query,
            plan.fit.query.write,
            plan.fit.model,
            plan.fit.four,
            plan.fit.parent,
            plan.fit.parent.symmetry,
            history,
            trial.grade,
            provider,
        )
    )
    paths.update(
        p.resolve()
        for p in (
            Path(__file__),
            data.OBS,
            data.DATA,
            main.PATH,
            extra.PATH,
            plan.fit.PATH,
            extra.learner.PATH,
            plan.fit.four.PATH,
            data.old.INPUT,
            data.old.OBS,
        )
    )
    return sorted(paths)


def hashes():
    return {str(p.relative_to(trial.repo)): sha(p) for p in files()}


def policies():
    obs, source, old = main.load()
    choice = b.fresh.read(main.PATH)
    other = b.fresh.read(extra.PATH)
    main.verify(source, old, choice)
    extra.verify(other, extra.weights(), source)
    joint = choice | {"policies": choice["policies"] | other["policies"]}
    assert len(joint["policies"]) == 34
    return obs, source, choice, other, joint


def unmask(head):
    verify.publication(files(), head)
    obs, source, choice, other, joint = policies()
    with fresh.registered():
        answers = stage.answers(obs, joint["policies"])
    pred = stage.resolve(joint, answers)
    # Audit both receipts only after all decisions and point forecasts are fixed.
    links = []
    for item in obs["entries"]:
        v = item["version"]
        with fresh.active(v):
            for _, s, origins, j in data.panel.assigned(v, item["data"]):
                pair = [
                    data.panel.receipt.open_record(o, s, k)
                    for k, o in enumerate(origins)
                ]
                links.append([bool(pair[j]), bool(pair[1 - j])])
    flags = np.array(links)
    assert flags.shape == (256, 2)
    assert (flags.reshape(16, 4, 4, 2).sum(2) == 2).all()
    codes = flags[:, 0].astype(int) + 2 * flags[:, 1].astype(int)
    assert (np.sort(codes.reshape(-1, 4), axis=1) == np.arange(4)).all()
    state = data.flatten(source["entries"])
    full = (state["mass"] * state["forecast"]).sum(-1)
    for k, row in joint["policies"].items():
        t, j = np.asarray(row["actions"]).T
        reply = flags[np.arange(256), j]
        np.testing.assert_array_equal(reply, answers[k])
        selected = state["conditional"][np.arange(256), :, j, reply.astype(int)]
        expected = np.where(np.arange(64)[None, :] < t[:, None], full, selected)
        np.testing.assert_allclose(pred[k], expected, atol=1e-9, rtol=0)
    return (
        obs,
        source,
        choice,
        other,
        joint,
        pred,
        flags,
        {
            "run": 1468,
            "publication": head,
            "choices": [digest(choice), digest(other)],
            "answers": answers,
            "predictions": {k: digest(p.tolist()) for k, p in pred.items()},
            "audit": links,
            "checks": 34 * 256,
        },
    )


def load(create=None):
    if create is not None:
        assert not SEAL.exists() and not any(target(v).exists() for v in fresh.VERSIONS)
    head = create if create is not None else b.fresh.read(ANS)["publication"]
    obs, source, choice, other, joint, pred, flags, ans = unmask(head)
    if create is not None and not ANS.exists():
        b.fresh.write(ANS, ans)
    assert ans == b.fresh.read(ANS)
    state = data.flatten(source["entries"])
    pred["none"] = np.asarray(choice["direct"])
    idx = flags[:, 0].astype(int) + 2 * flags[:, 1].astype(int)
    pred["both"] = state["forecast"][np.arange(256), :, idx]
    groups = list(choice["policies"]), list(other["policies"])
    seal = {
        "run": 1468,
        "files": hashes(),
        "observations": digest(obs),
        "inputs": digest(source),
        "newTargets": 16384,
        "choices": ans["choices"],
        "answers": digest(ans),
        "groups": groups,
        "primaries": [plan.PRIMARY, extra.PRIMARY],
        "forecasts": {k: digest(p.tolist()) for k, p in pred.items()},
    }
    # Lists are ordered as stored in the released JSON files.
    seal["groups"] = list(groups)
    if create is not None:
        with SEAL.open("x") as f:
            json.dump(seal, f, indent=2, sort_keys=True)
            f.write("\n")
    assert seal == json.loads(SEAL.read_bytes())
    actions = {k: np.asarray(row["actions"]) for k, row in joint["policies"].items()}
    return obs["entries"], source["entries"], pred, actions, flags, groups, digest(seal)


def decode(item, entry, arc, key):
    v = item["version"]
    assert v == entry["version"] == arc["run"] and arc["seal"] == key
    assert set(arc["outcomes"]) == {"795", "796"} and len(arc["publication"]) == 40
    ids, y, phases = [], [], []
    with fresh.active(v):
        for run in (795, 796):
            provider.select_fixture(run)
            part = arc["outcomes"][str(run)]
            rows = trial.recipients(item, run)
            assert set(part) == {s["meta"]["name"] for s in rows}
            for s in rows:
                meta, split, g = s["meta"], s["split"], s["group"]
                packets = part[meta["name"]]
                ids.extend(x["receipt"]["attempt"] for x in packets)
                y.append(
                    [
                        provider.verified_outcome(meta, r, z, key, split)
                        for r, z in zip(s["rows"], packets, strict=True)
                    ]
                )
                phase = np.zeros(64, int)
                if run == 795:
                    start, end, _ = provider.excursion(provider.domain(split), g)
                    if v >= 1476:
                        assert (
                            2 <= start <= 7 or 38 <= start <= 43
                        ) and 5 <= end - start <= 15
                    else:
                        assert 4 <= start <= 36 and 8 <= end - start <= 20
                    kind = 2 if provider.faulty_channel(split, g) else 1
                    phase[start:end] = kind
                    phase[end:] = kind + 2
                phases.append(phase)
    assert ids == entry["ids"] and np.shape(y) == (16, 64)
    assert np.bincount(np.max(phases, axis=1), minlength=5).tolist() == [8, 0, 0, 4, 4]
    assert len(set(ids)) == 1024 and np.isin(y, [0, 1]).all()
    return np.array(y), np.array(phases)


def acquire(expected):
    obs, states, _, _, _, _, key = load()
    assert expected == key
    head = verify.publication([ANS, SEAL, *files()])
    folder = Path(
        subprocess.check_output(
            ["git", "rev-parse", "--absolute-git-dir"], cwd=trial.repo, text=True
        ).strip()
    )
    for item, entry in zip(obs, states, strict=True):
        v = item["version"]
        path = target(v)
        if path.exists():
            raw = b.fresh.read(path)
            assert raw["publication"] == head
            decode(item, entry, raw, key)
            continue
        with (folder / f"rtm-receipt-{v}.started").open("x") as f:
            f.write(head + " " + key + "\n")
        out = {}
        with fresh.active(v):
            for run in (795, 796):
                provider.select_fixture(run)
                out[str(run)] = provider.outcomes_for(trial.recipients(item, run), key)
        arc = {"run": v, "seal": key, "publication": head, "outcomes": out}
        decode(item, entry, arc, key)
        b.fresh.write(path, arc)
        decode(item, entry, b.fresh.read(path), key)
        print(v, sha(path), flush=True)


def secondary(arms, y, phase, flags, actions, counts):
    assert len(arms) == 36 and all(
        p.shape == y.shape and p.min() >= 0 and p.max() <= 1 for p in arms.values()
    )
    loss = {k: (v - y) ** 2 for k, v in arms.items()}
    loss["coin"] = 0.5 * (loss["always_a"] + loss["always_b"])
    main_loss = loss[extra.PRIMARY]
    vs = {
        k: trial.grade.compare(v - main_loss, counts)
        for k, v in loss.items()
        if k != extra.PRIMARY
    }
    marks = {
        "matched": flags[..., 0],
        "wrong": ~flags[..., 0],
        "ruleReturn": phase == 3,
        "channelReturn": phase == 4,
    }
    protection = {
        k: float((loss["off"] - main_loss)[mask].mean()) for k, mask in marks.items()
    }
    excess = {
        k: float((main_loss - loss["always_a"])[marks[k]].mean())
        for k in ("matched", "wrong")
    }
    guard = min(protection.values()) >= 0 and max(excess.values()) <= 0.0005
    passed = guard and all(
        v["gain"] >= 0.0005 and v["bounds"][0] > 0 and min(v["families"]) > 0
        for k, v in vs.items()
        if k not in ("none", "both")
    )
    act = actions[extra.PRIMARY]
    decisions = {}
    for k, v in actions.items():
        diff = (v != act).any(-1)
        np.testing.assert_array_equal(arms[k][~diff], arms[extra.PRIMARY][~diff])
        decisions[k] = {
            "different": int(diff.sum()),
            "meanStep": float(v[..., 0].mean()),
            "atStart": int((v[..., 0] == 0).sum()),
            "b": int(v[..., 1].sum()),
        }
    return {
        "pass": passed,
        "guard": guard,
        "groupsVsOff": protection,
        "excess": excess,
        "vs": vs,
        "brier": {k: float(v.mean()) for k, v in loss.items()},
        "decisions": decisions,
    }


def report():
    obs, states, pred, acts, flags, groups, key = load()
    rows, targets, heads = [], {}, set()
    for item, entry in zip(obs, states, strict=True):
        v = item["version"]
        arc = b.fresh.read(target(v))
        rows.append(decode(item, entry, arc, key))
        targets[v] = sha(target(v))
        heads.add(arc["publication"])
    assert len(heads) == 1
    head = verify.publication([ANS, SEAL, *files()], heads.pop())
    y, phase = map(np.stack, zip(*rows, strict=True))
    counts = trial.grade.draws()
    panels = {}
    for label, start in (("usual", 0), ("shifted", 8)):
        sl = slice(start, start + 8)
        arms = {k: v.reshape(16, 16, 64)[sl] for k, v in pred.items()}
        choices = {k: v.reshape(16, 16, 2)[sl] for k, v in acts.items()}
        f = flags.reshape(16, 16, 2)[sl]
        primary = prior.evaluate(
            {k: arms[k] for k in [*groups[0], "none", "both"]},
            y[sl],
            phase[sl],
            f,
            {k: choices[k] for k in groups[0]},
            counts,
        )
        extension = secondary(arms, y[sl], phase[sl], f, choices, counts)
        assert all(extension["brier"][k] == v for k, v in primary["brier"].items())
        panels[label] = {"original": primary, "horizon": extension}
    return {
        "run": 1468,
        "newTargets": 16384,
        "commitment": key,
        "publication": head,
        "targets": targets,
        "panels": panels,
        "pass": all(v["original"]["pass"] for v in panels.values()),
        "aux": all(v["original"]["aux"] for v in panels.values()),
        "horizonPass": all(v["horizon"]["pass"] for v in panels.values()),
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Checks require assertions")
    p = argparse.ArgumentParser()
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--open")
    mode.add_argument("--acquire")
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.open:
        print(load(args.open)[-1])
    elif args.acquire:
        acquire(args.acquire)
    else:
        b.decoder.print_report(report())
