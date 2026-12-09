"""PyTorch tensor path for the frozen RTM reference, with supplied B membership."""

import json
import math
import platform
import sys
from itertools import combinations

import torch
from torch.nn import functional as F


def affine(weights, value, width, bias=True):
    end = width * value.shape[-1]
    return F.linear(value, weights[:end].reshape(width, -1), weights[end:] if bias else None)


def features(table, category):
    embedding = table[torch.arange(table.shape[0], device=table.device), category].tanh()
    mask = category >= 2
    return embedding, mask, torch.cat((embedding.flatten(-2), mask.to(table.dtype)), dim=-1)


def pair_signature(embedding, pairs):
    left, right = embedding[..., pairs[0], :], embedding[..., pairs[1], :]
    return torch.cat((left, right, left * right), dim=-1)


def pair_state(weights, query, rows, mass, constants):
    qe, qm = query
    re, rm = rows
    pairs = torch.tensor(list(combinations(range(constants["J"]), 2)), device=qe.device).T
    distances = (pair_signature(re, pairs) - pair_signature(qe, pairs)).square().mean(dim=-1)
    eligible = qm[pairs[0]] & qm[pairs[1]] & rm[:, pairs[0]] & rm[:, pairs[1]]
    contributions = (-distances * (1 + weights["scale"].sigmoid())).exp()
    contributions = contributions * eligible * mass[:, None] / constants["P"]
    centers = weights["slot"].reshape(constants["P"], constants["d"]).tanh()
    return centers, contributions


def persistent_state(weights, embedding, keys, values, mass, rows, slots, constants):
    index = {row["revision"]: i for i, row in enumerate(rows)}
    width, limit, d = constants["M"], constants["P"], constants["d"]
    shared = weights["slot"][:d].tanh()
    gamma = 1 + weights["scale"][0].sigmoid()
    points = embedding.mean(dim=1)
    centers, sums, counts = [], [], []
    for slot in slots:
        indices = [index[member] for member in slot["members"]]
        w = mass[indices]
        center = (w @ points[indices] / w.sum() + shared).tanh()
        key = affine(weights["Wc"], center, width).tanh()
        contribution = w * (-gamma * (keys[indices] - key).square().mean(dim=-1)).exp()
        centers.append(center)
        sums.append(contribution @ values[indices])
        counts.append(contribution.sum())
    count = len(slots)
    pad = limit - count
    centers = torch.stack(centers) if count else mass.new_zeros((0, d))
    sums = torch.stack(sums) if count else mass.new_zeros((0, width))
    counts = torch.stack(counts) if count else mass.new_zeros((0,))
    return F.pad(centers, (0, 0, 0, pad)), F.pad(sums, (0, 0, 0, pad)), F.pad(counts, (0, pad))


def forward(case, constants, shapes, device):
    c = constants
    y_count, width, hidden = c["Y"], c["M"], c["H"]
    p = torch.tensor(case["params"], dtype=torch.float64, device=device, requires_grad=True)
    w = dict(zip((name for name, _ in shapes), p.split([size for _, size in shapes])))
    table = w["emb"].reshape(c["J"], c["V"][0], c["d"])
    query, rows = case["query"], case["rows"]
    qe, qm, qx = features(table, torch.tensor(query["x"], device=device))
    categories = torch.tensor([row["x"] for row in rows], dtype=torch.long, device=device).reshape(-1, c["J"])
    re, rm, rx = features(table, categories)
    mass = p.new_tensor([row["w"] for row in rows])
    outcomes = torch.tensor([y_count if row["y"] is None else row["y"] for row in rows],
                            dtype=torch.long, device=device)
    outcome = F.one_hot(outcomes, y_count + 1).to(p.dtype)
    keys = affine(w["Wk"], rx, width).tanh()
    values = torch.cat((outcome, affine(w["Wu"], torch.cat((rx, outcome), dim=-1), c["U"]).tanh()), dim=-1)
    h = affine(w["Wh"], qx, hidden).tanh()
    kq = (affine(w["Wk"], qx, width) + affine(w["Wq"], h, width, bias=False)).tanh()
    eps = c["eps"]
    ready = qm.all()

    if case["kind"] == "A":
        centers, contributions = pair_state(w, (qe, qm), (re, rm), mass * ready, c)
        sums, counts = contributions.T @ values, contributions.sum(dim=0)
        slot_keys = affine(w["Wc"], centers, width).tanh()
    else:
        slots = case["structure"]["slots"]
        centers, sums, counts = persistent_state(w, re, keys, values, mass, rows, slots, c)
        slot_keys = affine(w["Wc"], centers, width).tanh()

    slot_values = affine(w["Wr"], torch.cat((centers, sums / (counts[:, None] + eps),
                                            (1 + counts).log()[:, None]), dim=-1), width).tanh()
    inverse_width = 1 / math.sqrt(width)
    episodic = mass * (keys @ kq * inverse_width).exp() * ready
    relational = counts * (slot_keys @ kq * inverse_width).exp() * ready
    m_e = (episodic @ values) / (episodic.sum() + eps)
    m_r = (relational @ slot_values) / (relational.sum() + eps)
    memory = torch.cat((m_e, m_r))
    gate = affine(w["gate"], torch.cat((h, memory)), 1).sigmoid() * (ready & (mass > 0).any())
    updated = h + gate * affine(w["Wo"], memory, hidden, bias=False)
    prior = p.new_tensor(query["p0"])
    logits = affine(w["Wy"], updated, y_count) + prior.log()
    probabilities = (1 - c["kappa"]) * logits.softmax(dim=-1) + c["kappa"] * prior
    result = {name: data.detach().tolist() for name, data in
              (("p", probabilities), ("h", h), ("hp", updated), ("mE", m_e), ("mR", m_r))}
    result["state"] = [{"S": s, "n": n} for s, n in zip(sums.detach().tolist(), counts.detach().tolist())]
    result["loss"] = result["grad"] = None
    if query["y"] is not None:
        loss = -probabilities[query["y"]].log()
        result["loss"] = loss.item()
        result["grad"] = torch.autograd.grad(loss, p)[0].tolist()
    return result


if __name__ == "__main__":
    config = json.load(sys.stdin)
    target = torch.device(sys.argv[1])
    if target.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable for RTM parity")
    results = [forward(case, config["constants"], config["shapes"], target) for case in config["cases"]]
    print(json.dumps({"python": platform.python_version(), "pytorch": torch.__version__,
                      "device": str(target), "results": results}, allow_nan=False))
