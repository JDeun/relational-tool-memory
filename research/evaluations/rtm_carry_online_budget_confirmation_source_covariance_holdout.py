"""R5762. Fixed-time holdouts from public uv and Ruff CI, no outcome column for inference."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_confirmation_source_covariance_capture as capture
import rtm_carry_online_budget_confirmation_source_covariance_pack as pack

score = pack.score
cv = pack.cv
train = score.train
REG = "9be9a3111c4fc42816ce655d5a886a6fcf5d471e"
REPOS = ("uv", "ruff")
DIGESTS = (
    "e80661a200651edb07d3426cc018d01352ed8756245117d2b653927bb9778bdc",
    "5baab05ff9c8d49dfb22e3ba582a957621541bf31575b65f3bcbacc51e7ccf29",
)
DEST = score.path(5762, "holdout_inputs")
KEYS = ("run", "registration", "sizes")


def exclude():
    heads = train.old_heads()
    known = [
        (train.DEST, score.fit.LOCK),
        *((score.path(n, k), lock) for n, k, lock in cv.replay.SOURCES),
    ]
    service = cv.replay.mask.transfer
    known.append((service.cal.DEST, service.LOCK))
    for path, digest in known:
        score.source.prev.verify(path, digest)
        original = path.with_name(path.stem + "_runs.json")
        if score.check.sha(original) != json.loads(path.read_text())["metadata"]:
            raise ValueError("Unexpected prior CI metadata")
        heads.update(r["head_sha"] for r in json.loads(original.read_text()))
    return heads


def load(root, repo):
    path = root / score.path(5762, f"holdout_{repo}_runs").name
    if score.check.sha(path) != DIGESTS[REPOS.index(repo)]:
        raise ValueError("Unexpected public metadata")
    return capture.validate(repo, json.loads(path.read_text()))


def construct(rows, excluded):
    periods = {}
    for name, (begin, end) in capture.WINDOWS.items():
        records = [r for r in rows if begin <= r["created_at"] <= end]
        observed = [r for r in records if r["event"] in ("push", "pull_request")]
        if name == "calibration":
            earlier = []
        v, drops = train.construct(observed, earlier, excluded, train.seconds(end))
        drops["otherEvent"] = len(records) - len(observed)
        if len(records) != len(v["ids"]) + sum(drops.values()):
            raise ArithmeticError("Unreconciled cohort")
        periods[name] = {"count": len(records), "kept": len(v["ids"]), "dropped": drops}
        if name == "calibration":
            earlier = observed
            a = np.log1p(v["observations"][:, :12])
            location = a.mean(0)
            spread = np.where(a.std(0) > 0, a.std(0), 1.0)
            limits = np.floor(np.quantile(v["duration"], [0.25, 0.5])).astype(int)
            if limits[1] <= limits[0]:
                raise ValueError("Indistinguishable delay thresholds")
    v.update(
        location=location,
        spread=spread,
        limits=limits,
        x=train.scale(v["observations"], location, spread),
        y=train.encode(v["duration"], limits),
        recent=train.encode(v["observations"][:, :4], limits),
    )
    if set(v["head"]) & excluded or len(set(v["head"])) != len(v["head"]):
        raise ValueError("Reused prediction target")
    return v, periods


def prepare(root):
    prior, _ = cv.inputs._training()
    excluded = exclude()
    data = {}
    stats = {}
    output = []
    for repo in REPOS:
        rows = load(root, repo)
        v, info = construct(rows, excluded)
        info["hours"] = len(np.unique(v["start"] // 3600))
        info["limits"] = v["limits"].tolist()
        info["previousCommitOverlap"] = len({r["head_sha"] for r in rows} & excluded)
        data[repo] = v
        stats[repo] = info
        output.append(pack.build(v, prior))
    summary = {
        "run": 5762,
        "registration": REG,
        "sizes": [len(z["base"]) for z in output],
        "sources": DIGESTS,
        "workflows": capture.WORKFLOWS,
        "windows": capture.WINDOWS,
        "stats": stats,
        "previousHeads": len(excluded),
        "commonHeads": len(set(data["uv"]["head"]) & set(data["ruff"]["head"])),
        "prior": prior.tolist(),
        "order": REPOS,
    }
    return summary, {k: np.concatenate([z[k] for z in output]) for k in output[0]}, data


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path, nargs="?", default=DEST.parent)
    doc, raw, _ = prepare(parser.parse_args().root)
    score.source.store_results(doc, raw, DEST, KEYS)
