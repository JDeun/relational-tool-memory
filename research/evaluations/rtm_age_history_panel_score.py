"""R1164. Read the original signed timing trial without issuing any requests."""

import argparse
import json
import subprocess

import numpy as np
import rtm_age_history_panel as prep
import torch

test, trial, seal = prep.test, prep.trial, prep.seal
DIRECT = "22ffb717f7bc5b9acfc38bd874ce1b412e3e8c9d1868b93f200719b81bb81826"


def validate(publication, main):
    assert len(publication) == 40 and all(c in "0123456789abcdef" for c in publication)
    doc = json.loads(prep.SEAL.read_bytes())
    assert doc == prep.manifest(main)
    for path in [prep.SEAL, *prep.files()]:
        rel = str(path.resolve().relative_to(trial.repo))

        def git(*args):
            return subprocess.check_output(
                ["git", *args], cwd=trial.repo, text=True
            ).strip()

        assert git("rev-parse", f"{publication}:{rel}") == git("hash-object", rel)
    return doc["commitment"]


def block(pred, y, choices, unique):
    assert pred.shape == (121, 16, 64) and y.shape == (16, 64)
    loss = ((pred - y) ** 2).mean((1, 2))
    gain = loss[1:] - loss[0]
    dist = ((pred[1:] - pred[0]) ** 2).mean((1, 2))
    out = {}
    for k, p in choices.items():
        p = np.asarray(p)
        assert p.shape == (120, 16) and p.min() >= 0
        np.testing.assert_allclose(p.sum(1), 1.0, atol=1e-12, rtol=0)
        side = np.stack([p[prep.task.K, i] for i in (prep.swap.I, prep.swap.J)], axis=1)
        hit = side.sum(1)
        success = (side * unique).sum(1)
        out[k] = [
            float(hit.mean()),
            float(success.mean()),
            float((dist * (1 - success)).mean()),
            float((gain * success).mean()),
        ]
    return out


def summary(rows, direct):
    results = {}
    for name, source in rows.items():
        stats = {}
        for k in source[0]:
            by = np.array([x[k] for x in source]).reshape(32, 2, 4).mean(1)
            stats[k] = dict(
                zip(
                    ("hit", "repair", "remaining", "gain"),
                    by.mean(0).tolist(),
                    strict=True,
                )
            ) | {"hits": by[:, 0].tolist()}
        t = stats["table"]
        ok = (
            t["hit"] >= 0.175
            and t["remaining"]
            < min(v["remaining"] for k, v in stats.items() if k != "table")
            and t["gain"] > max(0.0, stats["uniform"]["gain"])
        )
        results[name] = {"policies": stats, "pass": ok}
    best = max(results[n]["policies"]["table"]["hit"] for n in direct)
    base = np.array(results["off"]["policies"]["table"]["hits"])
    for n, item in results.items():
        if n not in direct:
            t = item["policies"]["table"]
            wins = int((np.asarray(t["hits"]) - base > 1e-12).sum())
            item.update(
                winsOff=wins,
                margin=t["hit"] - best,
                internalPass=wins >= 24 and t["hit"] - best >= 0.02,
            )
    return results


def cohort(data, models, x, signals, y, direct):
    ids = np.array(data["indices"])
    assert data["indices"] == models["indices"]
    truth = y.reshape(256, 64)[ids]
    cohort = x.reshape(256, 64, 16)[ids]
    high = float(2 * cohort[0, -1, 2:8].sum())
    params = {
        k: prep.study.curve.endpoints(cohort, s.reshape(256, 64)[ids].ravel(), high)
        for k, s in signals.items()
    }
    rows = {k: [] for k in params}
    for a, b in zip(data["blocks"], models["blocks"], strict=True):
        assert all(a[k] == b[k] for k in ("seed", "past", "after", "unique", "rates"))
        after = np.asarray(a["after"])
        rates = np.asarray(a["rates"])
        for name, v in (a["models"] | b["models"]).items():
            pred = prep.predictions(params[name], rates, after)
            assert prep.study.sha(pred) == v["forecast"]
            rows[name].append(
                block(pred, truth[after], v["choices"], np.asarray(a["unique"]))
            )
    return summary(rows, direct)


def report():
    # First replay all primary signed outcomes and checks.
    original = trial.report()
    heads = {v["publication"] for v in original["outcomes"].values()}
    for head in heads:
        key = validate(head, original["commitment"])
    a, b = [test.b.fresh.read(p) for p in (prep.DIRECT, prep.INTERNAL)]
    assert (
        test.digest(a) == DIRECT
        and a == prep.prepare(False)
        and b == prep.prepare(True)
    )
    _, items, x, base = seal.inputs()
    direct = prep.signals(x, base, False)
    signals = direct | prep.signals(x, base, True)
    targets = np.stack(
        [
            trial.decode(
                e["version"],
                e,
                test.b.fresh.read(seal.target(e["version"])),
                original["commitment"],
            )[0]
            for e in items
        ]
    )
    results = {
        k: cohort(v, b["panels"][k], x, signals, targets, direct)
        for k, v in a["panels"].items()
    }
    return {
        "run": 1164,
        "newTargets": 0,
        "original": test.digest(original),
        "commitment": key,
        "panels": results,
        "pass": all(v["pass"] for t in results.values() for v in t.values()),
        "internalPass": all(
            t[m]["internalPass"] for t in results.values() for m in seal.MODELS
        ),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    if parser.parse_args().verify:
        _, _, main = seal.load()
        print(validate(trial.publication(), main))
    else:
        test.b.decoder.print_report(report())
