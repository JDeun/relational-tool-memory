"""R1085–92. Issue one signed non-target recheck for each published audit position."""

import argparse
import subprocess
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path

import rtm_age_audit_plan as plan
import rtm_confirmation_trial as checks
import torch

b, root, digest = plan.b, plan.root, plan.digest
fresh = plan.fresh
provider = fresh.provider
RAW = root / "rtm-autoresearch-1085-signed.json.gz"
LOCK = "1b65a8526380d022332f4f7d4c5aa8db272732bf01a1f0d7575dae8f5e27fd50"
REPO = Path(__file__).resolve().parents[2]


def published(paths):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=REPO, text=True).strip()

    head = git("rev-parse", "HEAD")
    ref = "refs/heads/research/rtm-cross-backbone-evaluation"
    assert (
        git("remote", "get-url", "origin")
        == "https://github.com/JDeun/relational-tool-memory.git"
    )
    assert git("ls-remote", "origin", ref).split() == [head, ref]
    for path in paths:
        rel = str(Path(path).resolve().relative_to(REPO))
        assert git("rev-parse", f"{head}:{rel}") == git("hash-object", rel)
    return head


def read_one(weights, scope, choice, pos, calls, folder, saved):
    scope = deepcopy(scope)
    source = scope["meta"]["source"]
    src, _, _ = checks.causes.primary(weights, scope, blind=True)
    steps = [j for j, row in enumerate(scope["rows"]) if "degraded" in row][:4]
    t = choice["step"]
    assert (
        steps[choice["index"]] == t
        and checks.read(src, t, "degraded") == choice["degraded"]
    )
    row = scope["rows"][t]
    assert "confirm" not in row
    src.call = None
    if saved is not None:
        row["confirm"] = saved["records"][pos]["packets"]
    else:
        path = folder / f"extra-{pos}.json.gz"
        if path.exists():
            old = b.fresh.read(path)
            assert old["key"] == LOCK
            row["confirm"] = old["packets"]
        else:
            with path.with_suffix(".started").open("x") as stream:
                stream.write(LOCK)
            src.call = calls[source]
    bit = int(checks.read(src, t, "confirm"))
    assert bit in (0, 1) and len(row["confirm"]) == 2
    if src.call is not None:
        b.fresh.write(path, {"key": LOCK, "packets": row["confirm"]})
    return {"source": source, "bit": bit, "packets": row["confirm"]}


def collect(saved=None, folder=None):
    assert (folder is None) != (saved is None)
    doc = b.fresh.read(plan.PLAN)
    assert digest(doc) == LOCK
    publication = (
        saved["publication"]
        if saved is not None
        else published([plan.PLAN, __file__, plan.__file__, fresh.__file__])
    )
    assert len(publication) == 40
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    records = []
    for v, item in zip(plan.VERSIONS, doc["entries"], strict=True):
        assert item["version"] == v
        choices = {c["group"]: c for c in item["choices"]}
        assert sorted(choices) == [i for i, m in enumerate(item["matched"]) if m]
        with fresh.active(v):
            for lane, run in enumerate((795, 796)):
                provider.select_fixture(run)
                with (
                    provider.witnesses()
                    if saved is None
                    else nullcontext(None) as calls
                ):
                    for i, scope in enumerate(item["data"]["groups"][str(run)]):
                        j = 16 * lane + i
                        if j not in choices:
                            continue
                        record = read_one(
                            weights,
                            scope,
                            choices[j],
                            len(records),
                            calls,
                            folder,
                            saved,
                        )
                        records.append({"version": v, "group": j, **record})
        if saved is None:
            print(v, len(records), flush=True)
    assert len(records) == 128
    result = {"run": 1085, "publication": publication, "plan": LOCK, "records": records}
    if saved is not None:
        assert result == saved
    return result


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path)
    args = parser.parse_args()
    if args.folder:
        assert not RAW.exists()
        value = collect(folder=args.folder)
        b.fresh.write(RAW, value)
    else:
        value = collect(saved=b.fresh.read(RAW))
    print(digest(value))
