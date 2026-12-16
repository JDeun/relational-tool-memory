"""Infer parser support from verified historical executions before updating on target probes."""

import argparse
import json
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
from pathlib import Path

import numpy as np
import rtm_approval_coverage as coverage
import rtm_grouped_memory_training as grouped
import rtm_learned_approval_support as support
import rtm_learned_staged_policy as stage
import rtm_route_local_forecast as local
import rtm_route_structure_revision as revision
import torch
from rtm_approval_support_audit import verified_parser
from rtm_staged_relation_prior import CELLS

ESTIMATOR = "inferredLearned"
BASELINES = ("inferredDirect", "learnedSupport", "resetDirect", "uniform")
FLOOR = 1 / 64


def family_index():
    tags = sorted({local.family(gate, mask) for gate in range(1, 16) for mask in range(16)})
    indices = {tag: index for index, tag in enumerate(tags)}
    table = np.array([[indices[local.family(gate, mask)] for mask in range(16)] for gate in range(1, 16)])
    return tags, table


def history_fit(history):
    signed = local.extract(history)
    samples = {route: local.confirmed(signed[local.VERSIONS[0], route]) for route in (0, 1)}
    return fit_support(samples, history["evidenceSeal"])


def fit_support(samples, evidence_seal):
    tags, families = family_index()
    forced = set()
    grouped_masks = defaultdict(Counter)
    for observations in samples.values():
        for gate, known, seen in observations:
            match = (support.MASKS & known) == seen
            selected = np.unique(families[gate - 1, match])
            if len(selected) == 1:
                forced.add(int(selected[0]))
            grouped_masks[gate][known, seen] += 1
    free = sorted(set(range(len(tags))) - forced)
    members = np.ones((1 << len(free), len(tags)), dtype=bool)
    members[:, free] = (np.arange(len(members), dtype=np.uint32)[:, None] & (1 << np.arange(len(free)))) != 0
    logs = np.zeros(len(members))
    for gate, records in grouped_masks.items():
        admitted = members[:, families[gate - 1]]
        totals = admitted.sum(axis=-1)
        for (known, seen), count in records.items():
            hits = admitted[:, (support.MASKS & known) == seen].sum(axis=-1)
            with np.errstate(divide="ignore"):
                logs += count * np.log(np.divide(hits, totals, out=np.zeros_like(logs), where=totals != 0))
    assert np.isfinite(logs).any()
    posterior = support.normalize(np.exp(logs - logs.max()))
    inclusion = posterior @ members
    assert np.isclose(posterior.sum(), 1.) and np.allclose(inclusion[sorted(forced)], 1.)
    metadata = {"historySeal": evidence_seal, "rows": sum(map(len, samples.values())),
                "forcedFamilies": [tags[index] for index in sorted(forced)], "enumeratedFamilySets": len(members),
                "nonzeroFamilySets": int(np.count_nonzero(posterior)), "mapMass": float(posterior.max()),
                "inclusion": dict(zip(tags, inclusion.tolist(), strict=True))}
    return samples, families, members, posterior, inclusion, metadata


def covariates():
    signs = 2 * CELLS.astype(np.float64) - 1
    pairs = tuple(combinations(range(4), 2))
    difference = np.stack([signs[:, a] * signs[:, b] for (a, b) in pairs], axis=-1)
    cells = np.broadcast_to(signs, (16, 16, 4))
    relatives = np.broadcast_to(difference, (16, 16, len(pairs)))
    crosses = np.einsum("gi,mj->gmij", signs, signs).reshape(16, 16, 16)
    products = np.einsum("gi,mi->gmi", difference, difference)
    return np.concatenate((cells, relatives, crosses, products), axis=-1)


def fit_weights(observations, families, inclusion):
    library = torch.from_numpy(covariates())
    gate, known, seen = (np.array(col) for col in zip(*observations, strict=True))
    base = np.vstack((np.ones(16), inclusion[families]))
    with np.errstate(divide="ignore"):
        offsets = torch.from_numpy(np.log(base[gate]))
    match = torch.from_numpy((support.MASKS & known[:, None]) == seen[:, None])
    coefficients = torch.nn.Parameter(torch.zeros(library.shape[-1], dtype=torch.float64))
    training = library[gate]
    optimizer = torch.optim.LBFGS([coefficients], max_iter=100, line_search_fn="strong_wolfe",
                                  tolerance_grad=1e-10, tolerance_change=1e-13)

    def objective():
        optimizer.zero_grad()
        logits = training @ coefficients + offsets
        loss = (logits.logsumexp(-1) - logits.masked_fill(~match, -torch.inf).logsumexp(-1)).mean()
        loss = loss + .07 * coefficients.square().sum() / 2
        loss.backward()
        return loss

    initial = float(objective().detach())
    optimizer.step(objective)
    final = float(objective().detach())
    assert final < initial and torch.isfinite(coefficients).all()
    return (library @ coefficients.detach()).softmax(-1).numpy(), {"initialLoss": initial, "fittedLoss": final,
                                                                   "coefficients": coefficients.detach().tolist()}


def project(weights, families, members, posterior, *, complement=False):
    output = np.full((16, 16), 1 / 16)
    for gate, mapping in enumerate(families, 1):
        allowed = members[:, mapping] ^ complement
        weighted = allowed * weights[gate]
        total = weighted.sum(axis=-1, keepdims=True)
        per_set = np.divide(weighted, total, out=np.full_like(weighted, 1 / 16), where=total != 0)
        output[gate] = posterior @ per_set
    result = (1 - FLOOR) * output + FLOOR * support.UNIFORM
    assert np.allclose(result.sum(axis=-1), 1.) and np.all(result >= FLOOR / 16 - 1e-15)
    return result


def candidates(history, source, *, same_history_direct=False, extra_estimators=None):
    return candidate_arrays(history_fit(history), source, same_history_direct=same_history_direct,
                            extra_estimators=extra_estimators)


def candidate_arrays(support_fit, source, *, same_history_direct=False, extra_estimators=None):
    samples, families, members, posterior, inclusion, metadata = support_fit
    extra_estimators = extra_estimators or {}
    names = (ESTIMATOR, "inferredDirect", "inferredFrozenWeights")
    if same_history_direct:
        names += ("sameHistoryDirect",)
    assert not extra_estimators.keys() & set(names)
    offered = {name: {} for name in (*names, *extra_estimators)}
    metadata["weightFit"] = {}
    for route, observations in samples.items():
        learned, metrics = fit_weights(observations, families, inclusion)
        metadata["weightFit"][route] = metrics
        weights = {ESTIMATOR: learned, "inferredDirect": support.UNIFORM, "inferredFrozenWeights": source[route]["forecastTrained"]}
        if same_history_direct:
            weights["sameHistoryDirect"] = local.direct(observations)
        for name, fit in extra_estimators.items():
            weights[name], metrics = fit(observations, families, inclusion)
            metadata.setdefault("extraWeightFit", {}).setdefault(name, {})[route] = metrics
        for name, mass in weights.items():
            groups = []
            for complement in (False, True):
                conditional = project(mass, families, members, posterior, complement=complement)
                diffuse = conditional if name == "inferredDirect" else project(support.UNIFORM, families, members, posterior,
                                                                                complement=complement)
                groups.extend((revision.transform_models(conditional)[:-1], diffuse[None]))
            offered[name][route] = np.concatenate((*groups, support.UNIFORM[None]))
    family_prior = coverage.experiment.prior_weights()
    prior = np.r_[.4375 * family_prior, .4375 * family_prior, .125]
    return offered, prior, metadata


def fit_targets(tape, source, offered, prior):
    namespace = coverage.NAMESPACES[tape["run"]]
    assert tape["namespace"] == namespace
    signed = support.verified_calibration(tape, namespace, coverage.STRATEGIES)
    fitted, _ = support.fit(signed, source)
    for planner, scopes in signed.items():
        for scope, observations in scopes.items():
            for name, models in offered.items():
                posterior = support.posterior(models, prior, dict(enumerate(observations)))
                for route, distribution in enumerate(fitted[planner][scope]):
                    distribution[name] = np.einsum("h,hgm->gm", posterior, models[route])
    return fitted


def predict(tape, fitted):
    namespace = coverage.NAMESPACES[tape["run"]]
    predictions = {strategy: [] for strategy in coverage.STRATEGIES}
    for i, row in enumerate(tape["rows"]):
        role = row["transport"]
        evidence = (*row["initial"], row["effective"], row["preview"])
        current = row["effective"]["request"]
        scope = current["scope_id"]
        assert current["phase"] == "current" and current["profile"] == row["query"]
        for entry in evidence:
            checked = verified_parser(entry, role, namespace)["request"]
            assert checked["scope_id"] == scope and checked["episode"] == row["episode"]
        assert row["planSeal"] == grouped.seal({"initial": row["initial"], "effective": row["effective"],
                                               "point": row["preview"]["request"]["profile"]})
        for strategy in coverage.STRATEGIES:
            p = support.forecast(row, row["preview"], fitted[strategy][scope])
            expected = tape["forecasts"][strategy][i]
            assert all(abs(p[name] - prob) < 1e-12 for name, prob in expected.items())
            predictions[strategy].append(p)
    return predictions


def evaluate(history_path, tape, source_path):
    assert tape["sourceSha256"] == sha256(source_path.read_bytes()).hexdigest()
    source = coverage.experiment.calibration_source(source_path)
    offered, prior, metadata = candidates(stage.load_archive(history_path), source)
    fitted = fit_targets(tape, source, offered, prior)
    forecasts = predict(tape, fitted)
    seals = {planner: grouped.seal(readouts) for planner, readouts in forecasts.items()}
    truth, corrections = support.confirm_outcomes(tape, tape["namespace"], forecasts, fitted)
    assert corrections == 64 and len(truth) == 512
    summary = support.summarize(tape["rows"], forecasts, truth, challenger=ESTIMATOR)
    primary = summary[coverage.FIXED]["pairedGains"]
    gates = {"primary": all(primary[name]["interval"][0] > 0 for name in BASELINES),
             "novel": all(primary[name]["novel"] >= 0 for name in ("inferredDirect", "resetDirect", "uniform")),
             "alternateEvidence": all(readout["pairedGains"]["uniform"]["overall"] >= 0
                                      for planner, readout in summary.items() if planner != coverage.FIXED)}
    return {"run": 616 if tape["run"] == coverage.RUN else 617, "physicalRelease": tape["release"],
            "historySha256": sha256(history_path.read_bytes()).hexdigest(), "sourceSha256": tape["sourceSha256"],
            "historyFit": metadata, "cases": len(truth), "corrections": corrections, "gates": gates,
            "forecastSeals": seals, "summary": summary, "forecasts": forecasts}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(evaluate(args.history, stage.load_archive(args.archive), args.source), sort_keys=True, separators=(",", ":")))
