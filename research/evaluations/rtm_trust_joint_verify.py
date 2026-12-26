"""R1324-31. Confirm only frozen, published non-target sites. No target calls."""

import argparse
import subprocess
from pathlib import Path

import rtm_trust_joint_transfer as tx
import torch

trial, b, digest = tx.trial, tx.b, tx.digest
repo = Path(__file__).resolve().parents[2]
ref = "refs/heads/research/rtm-cross-backbone-evaluation"


def git(*args):
    return subprocess.check_output(["git", *args], cwd=repo, text=True).strip()


def publication(files, head=None):
    if head is None:
        head = git("rev-parse", "HEAD")
        assert (
            git("remote", "get-url", "origin")
            == "https://github.com/JDeun/relational-tool-memory.git"
        )
        assert git("ls-remote", "origin", ref).split() == [head, ref]
    assert len(head) == 40 and all(c in "0123456789abcdef" for c in head)
    for p in files:
        rel = str(p.resolve().relative_to(repo))
        assert git("rev-parse", f"{head}:{rel}") == git("hash-object", rel)
    return head


def files():
    return [
        trial.PATH,
        trial.HELD,
        tx.SITE,
        tx.sites.PATH,
        tx.sites.plan.price.PATH,
        Path(__file__),
        *[
            Path(mod.__file__)
            for mod in (
                tx,
                trial,
                trial.fresh,
                tx.sites,
                tx.read,
                tx.checks,
                tx.sites.choice,
                tx.sites.plan.policy,
            )
        ],
    ]


def inputs(key):
    sites = b.fresh.read(tx.SITE)
    doc = b.fresh.read(trial.PATH)
    held = b.fresh.read(trial.HELD)
    assert digest(sites) == key and sites["prices"] == tx.PRICES
    assert digest(doc) == held["observations"] == sites["source"]
    assert len(sites["cohorts"]) == len(doc["entries"]) == 8
    for v, item, plan in zip(
        trial.VERSIONS, doc["entries"], sites["cohorts"], strict=True
    ):
        assert item["version"] == plan["version"] == v and plan["lock"] == digest(item)
        assert plan["channel"] == "degraded" and len(plan["rows"]) == 32
        for row in plan["rows"]:
            assert row["wanted"] == sorted(
                {
                    a["steps"][j]
                    for a in row["arms"].values()
                    for j in a["picks"].values()
                }
            )
    return doc["entries"], sites["cohorts"]


def verify(key, folder=None):
    entries, cohorts = inputs(key)
    if folder is not None:
        assert not tx.PRED.exists()
        head = publication(files())
        cache = folder / "confirmations"
        cache.mkdir(exist_ok=True, parents=True)
        proofs = []
        for item, sites in zip(entries, cohorts, strict=True):
            v = item["version"]
            dest = folder / f"r{v}-confirmed.json.gz"
            if not dest.exists():
                data = tx.cohort(item, folder=cache, selection=sites)
                b.fresh.write(dest, data)
            saved = b.fresh.read(dest)
            assert saved == tx.cohort(item, saved=saved, selection=sites)
            proofs.append(saved)
            print(
                v,
                digest(saved),
                sum(len(r["packets"]) for r in saved["rows"]),
                flush=True,
            )
        data = {"run": 1324, "sites": key, "publication": head, "cohorts": proofs}
        b.fresh.write(tx.PRED, data)
        assert b.fresh.read(tx.PRED) == data
    else:
        data = b.fresh.read(tx.PRED)
        assert data["sites"] == key
        publication(files(), data["publication"])
        for item, plan, proof in zip(entries, cohorts, data["cohorts"], strict=True):
            assert plan == tx.cohort(item, saved=plan)
            assert proof == tx.cohort(item, saved=proof, selection=plan)
    print(digest(data))


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser()
    p.add_argument("--sites", required=True)
    p.add_argument("--folder", type=Path)
    args = p.parse_args()
    verify(args.sites, args.folder)
