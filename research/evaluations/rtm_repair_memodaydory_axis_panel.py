"""Audit signed pair coverage after isolating and centering agreement features."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaydory_axis_fit as branch
import rtm_repair_memodaydory_axis_grade as groups
import rtm_repair_memodaydory_compass as base
from rtm_repair_memodaydory_mistake_prepare import targets

REG = "6e9681159a4612056bc5de112f5d0759f72bea8b"
PRIOR = "f2f8bceb647a4d8187d7962997b0aae9bdc0d3e40eb4fdb2773b5b0508126586"
META = {
    "registration": REG,
    "prior": PRIOR,
    "study": base.META,
    "models": list(groups.MODELS),
    "order": ["same", "opposite"],
    "center": "same training only",
}
FIELDS = ("stop", "pred", "work")
SHARED = ("ref", "z", "orientation", "gate", "eligible")
STORED = ("selected", "scales", *FIELDS)


def aligned(x, y):
    return x.dtype == y.dtype and x.shape == y.shape and x.tobytes() == y.tobytes()


def verify_duplicate(record, prior):
    if set(record) != set(prior) or any(
        not aligned(v, prior[k]) for k, v in record.items()
    ):
        raise ArithmeticError("Historical model or archive changed")


def held(h, ref, sign, mode):
    weights, centers = [], []
    scores = np.empty(len(h), np.float64)
    if (
        sign.shape != (len(h),)
        or not np.isin(sign, (-1, 1)).all()
        or not np.array_equal(ref[:, 0], np.repeat(np.arange(3), 32))
    ):
        raise ValueError("Require three aligned panels and inferred relation signs")
    for i in range(3):
        test, train, y = base.train_fold(h, ref, i)
        w, c = branch.fit(train, y, mode)
        weights.append(w)
        centers.append(c)
        scores[test] = branch.predict(h[test], sign[test], (w, c))
    return np.stack(weights), np.stack(centers), scores


def replay(h, ref, source, full, widths, p):
    z, o = source["z"], source["orientation"]
    scale = base.evidence(z, o, p)["scales"]
    traces = {}
    for j, tag in enumerate(base.EDITS):
        rows = []
        for i in range(3):
            take = ref[:, 0] == i
            rows.append(
                base.write.apply(h[take], source[f"orientation{i}"], scale[j, take])
            )
        for key in rows[0]:
            traces[tag + "_" + key] = np.concatenate([r[key] for r in rows])
    return {**base.decide(z, o, p, full, widths, traces), **traces}


def capture():
    old = io.load(io.ROOT / "rtm-dory2-compass-e89925c4b/compass.json", PRIOR)
    verify_duplicate(base.capture(), old)
    h, ref, source, full, widths = base.inputs()
    inferred = np.where(source["z"] > 0, -1, 1)
    raw = {k: old[k] for k in SHARED}
    raw["pooledWeights"] = old["pairWeights"]
    records = [old]
    readouts = [old["pairScores"]]
    for mode in branch.MODES:
        w, c, p = held(h, ref, inferred, mode)
        raw[mode + "Weights"] = w
        raw[mode + "Centers"] = c
        readouts.append(p)
        records.append(replay(h, ref, source, full, widths, p))
    for key in ("gate", "eligible"):
        if not all(aligned(old[key], u[key]) for u in records):
            raise ArithmeticError("Common eligibility changed")
    raw["p"] = np.stack(readouts)
    for key in old:
        if key in STORED or key.partition("_")[0] in base.EDITS:
            raw[key] = np.stack([r[key] for r in records])
    return raw


def geometry(raw):
    """Persistent per-fold head tensors only, excluding the shared old heads."""
    w = raw["pooledWeights"][0].nbytes
    stored = {}
    for name in branch.MODES:
        wt, c = raw[name + "Weights"], raw[name + "Centers"]
        stored[name] = {
            "tableBytes": int(wt[0].nbytes + c[0].nbytes),
            "nonemptyBytes": int(
                wt[0].nbytes + (c[0, 0].nbytes if name == "centered" else 0)
            ),
        }
    return {"pooled": {"tableBytes": int(w), "nonemptyBytes": int(w)}, **stored}


def score(path, seal):
    raw = io.load(path, seal)
    meta = json.loads(path.read_text())
    if any(meta.get(k) != v for k, v in META.items()):
        raise ValueError("Unexpected protocol")
    verify_duplicate(capture(), raw)
    h, ref, source, full, widths = base.inputs()
    checks = {}
    for m, name in enumerate(groups.MODELS):
        data = {k: raw[k] for k in SHARED}
        data.update(
            {
                k: v[m]
                for k, v in raw.items()
                if k in STORED or k.partition("_")[0] in base.EDITS
            }
        )
        data["pairScores"] = raw["p"][m]
        base.scalar_check(data, full, widths)
        writes = {}
        for tag in base.EDITS:
            prefix = tag + "_"
            writes[tag] = base.write.audit(
                {k[len(prefix) :]: v for k, v in data.items() if k.startswith(prefix)}
            )
        audits = []
        for j in range(3):
            test, train, y = base.train_fold(h, ref, j)
            weights = raw[name + "Weights"][j]
            if m == 0:
                audits.append(base.pair.audit(train, y, weights))
            else:
                params = (weights, raw[name + "Centers"][j])
                audits.append(branch.audit(train, y, name, params))
                z = source["z"][test]
                s = np.where(z > 0, -1, 1)
                swapped = branch.predict(h[test, ::-1], s, params)
                np.testing.assert_allclose(
                    swapped, s * raw["p"][m, test], rtol=1e-12, atol=1e-12
                )
        if not all(a["roundedExact"] for a in audits):
            raise ArithmeticError("Independent rounded coefficients differ")
        checks[name] = {"fits": audits, "writes": writes}
    conflict = raw["z"] > 0
    if not (
        aligned(raw["separateWeights"][:, 1], raw["centeredWeights"][:, 1])
        and aligned(raw["p"][1, conflict], raw["p"][2, conflict])
    ):
        raise ArithmeticError("Uncentered branch changed")
    yes = np.concatenate(
        [targets(seed)[0].reshape(-1, 2) for _, seed, _ in base.SOURCES]
    )
    grade = groups.grade(raw, yes)
    if not all(item["sameAs4"] for item in grade["models"].values()):
        raise ArithmeticError("Direct readout parity failed")
    support = raw["eligible"]
    examples = [
        {
            "pair": int(i),
            "situation": int(ref[i, 3]),
            "p": raw["p"][:, i].tolist(),
            "accepted": raw["selected"][:, i].tolist(),
            "newExit": raw["stop"][:, 3, i].all(1).tolist(),
            "rightA": ((raw["p"][:, i] > 0) == yes[i, 0]).tolist(),
        }
        for i in np.flatnonzero(support)
    ]
    calls = {
        "diagnostic": len(yes),
        "eligible": int(support.sum()),
        "eligibleByBranch": [
            int((support & ~conflict).sum()),
            int((support & conflict).sum()),
        ],
    }
    return {
        "registration": REG,
        "seal": seal,
        "prior": PRIOR,
        "checks": checks,
        "weightsPerFold": geometry(raw),
        "callsPerModel": calls,
        "eligibleCases": examples,
        "reproduced": True,
        "oppositeUnchanged": True,
        **grade,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("collect", "score"))
    parser.add_argument("path", type=Path)
    parser.add_argument("--seal")
    args = parser.parse_args()
    if args.stage == "collect":
        if args.seal or args.path.exists() or args.path.with_suffix(".npz").exists():
            raise ValueError("Require new output")
        args.path.parent.mkdir(exist_ok=True, parents=True)
        io.save(args.path, META, capture())
    elif args.seal:
        print(json.dumps(score(args.path, args.seal), sort_keys=True, allow_nan=False))
    else:
        parser.error("Expected a manifest seal")
