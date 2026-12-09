"""PyTorch tensor path for the frozen RTM reference, with supplied B membership."""

import json
import math
import platform
import sys
from collections import Counter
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
    q, r = pair_signature(qe, pairs), pair_signature(re, pairs)
    distances = (q.square().sum(-1)[:, None, :] + r.square().sum(-1)[None, :, :]
                 - 2 * torch.einsum("qpd,rpd->qrp", q, r)).clamp_min(0) / q.shape[-1]
    query_eligible = qm[:, pairs[0]] & qm[:, pairs[1]] & qm.all(dim=-1, keepdim=True)
    row_eligible = rm[:, pairs[0]] & rm[:, pairs[1]]
    eligible = query_eligible[:, None, :] & row_eligible[None, :, :]
    contributions = (-distances * (1 + weights["scale"].sigmoid())).exp()
    contributions = contributions * eligible * mass[None, :, None] / constants["P"]
    centers = weights["slot"].reshape(constants["P"], constants["d"]).tanh()
    return centers, contributions


def slot_contributions(weights, embedding, keys, mass, rows, slots, constants):
    index = {row["revision"]: i for i, row in enumerate(rows)}
    width, d = constants["M"], constants["d"]
    shared = weights["slot"][:d].tanh()
    gamma = 1 + weights["scale"][0].sigmoid()
    points = embedding.mean(dim=1)
    for slot in slots:
        indices = [index[member] for member in slot["members"]]
        w = mass[indices]
        center = (w @ points[indices] / w.sum() + shared).tanh()
        key = affine(weights["Wc"], center, width).tanh()
        contribution = w * (-gamma * (keys[indices] - key).square().mean(dim=-1)).exp()
        yield center, indices, contribution


def persistent_state(weights, embedding, keys, values, mass, rows, slots, constants):
    width, limit, d = constants["M"], constants["P"], constants["d"]
    centers, sums, counts = [], [], []
    for center, indices, contribution in slot_contributions(weights, embedding, keys, mass, rows, slots, constants):
        centers.append(center)
        sums.append(contribution @ values[indices])
        counts.append(contribution.sum())
    count = len(slots)
    pad = limit - count
    centers = torch.stack(centers) if count else mass.new_zeros((0, d))
    sums = torch.stack(sums) if count else mass.new_zeros((0, width))
    counts = torch.stack(counts) if count else mass.new_zeros((0,))
    return F.pad(centers, (0, 0, 0, pad)), F.pad(sums, (0, 0, 0, pad)), F.pad(counts, (0, pad))


def read_batch(params, queries, rows, kind, structure, constants, shapes, *, memory_mask=None):
    c = constants
    y_count, width, hidden = c["Y"], c["M"], c["H"]
    device = params.device
    w = dict(zip((name for name, _ in shapes), params.split([size for _, size in shapes])))
    table = w["emb"].reshape(c["J"], c["V"][0], c["d"])
    qe, qm, qx = features(table, torch.tensor([q["x"] for q in queries], device=device))
    categories = torch.tensor([row["x"] for row in rows], dtype=torch.long, device=device).reshape(-1, c["J"])
    re, rm, rx = features(table, categories)
    mass = params.new_tensor([row["w"] for row in rows])
    outcomes = torch.tensor([y_count if row["y"] is None else row["y"] for row in rows],
                            dtype=torch.long, device=device)
    outcome = F.one_hot(outcomes, y_count + 1).to(params.dtype)
    keys = affine(w["Wk"], rx, width).tanh()
    values = torch.cat((outcome, affine(w["Wu"], torch.cat((rx, outcome), dim=-1), c["U"]).tanh()), dim=-1)
    h = affine(w["Wh"], qx, hidden).tanh()
    kq = (affine(w["Wk"], qx, width) + affine(w["Wq"], h, width, bias=False)).tanh()
    eps = c["eps"]
    ready = qm.all(dim=-1, keepdim=True)

    if kind == "A":
        centers, contributions = pair_state(w, (qe, qm), (re, rm), mass, c)
        sums, counts = contributions.transpose(-1, -2) @ values, contributions.sum(dim=1)
    else:
        assert kind == "B"
        centers, sums, counts = persistent_state(w, re, keys, values, mass, rows, structure["slots"], c)

    slot_keys = affine(w["Wc"], centers, width).tanh()
    if kind == "A":
        centers = centers.expand(len(queries), -1, -1)
    slot_values = affine(w["Wr"], torch.cat((centers, sums / (counts[..., None] + eps),
                                            (1 + counts).log()[..., None]), dim=-1), width).tanh()
    inverse_width = 1 / math.sqrt(width)
    episodic = mass * (kq @ keys.T * inverse_width).exp() * ready
    relational = counts * (kq @ slot_keys.T * inverse_width).exp() * ready
    m_e = (episodic @ values) / (episodic.sum(dim=-1, keepdim=True) + eps)
    m_r = (relational[:, None, :] @ slot_values).squeeze(1) / (relational.sum(dim=-1, keepdim=True) + eps)
    if memory_mask is not None:
        assert kind == "B" and tuple(memory_mask) in ((1, 0), (0, 0))
        m_e = m_e * memory_mask[0]
        m_r = m_r * memory_mask[1]
    memory = torch.cat((m_e, m_r), dim=-1)
    gate = affine(w["gate"], torch.cat((h, memory), dim=-1), 1).sigmoid() * (ready & (mass > 0).any())
    updated = h + gate * affine(w["Wo"], memory, hidden, bias=False)
    prior = params.new_tensor([query["p0"] for query in queries])
    logits = affine(w["Wy"], updated, y_count) + prior.log()
    probabilities = (1 - c["kappa"]) * logits.softmax(dim=-1) + c["kappa"] * prior
    return {"p": probabilities, "h": h, "hp": updated, "mE": m_e, "mR": m_r,
            "sums": sums.expand(len(queries), -1, -1), "counts": counts.expand(len(queries), -1)}


def batch_loss(params, queries, rows, kind, structure, constants, shapes):
    groups = Counter(query["g"] for query in queries)
    known = [query for query in queries if query["y"] is not None]
    assert known, "no labeled queries"
    p = read_batch(params, known, rows, kind, structure, constants, shapes)["p"]
    targets = torch.tensor([query["y"] for query in known], device=p.device)
    weights = p.new_tensor([1 / groups[query["g"]] for query in known])
    nll = -p.gather(1, targets[:, None]).log().squeeze(1)
    return (weights @ nll) / weights.sum() + constants["l2"] * params.square().mean() / 2


def forward(case, constants, shapes, device):
    query, rows = case["query"], case["rows"]
    p = torch.tensor(case["params"], dtype=torch.float64, device=device, requires_grad=True)
    tensors = read_batch(p, [query], rows, case["kind"], case.get("structure"), constants, shapes)
    result = {name: tensors[name][0].detach().tolist() for name in ("p", "h", "hp", "mE", "mR")}
    sums, counts = (tensors[name][0].detach().tolist() for name in ("sums", "counts"))
    result["state"] = [{"S": s, "n": n} for s, n in zip(sums, counts)]
    result["loss"] = result["grad"] = None
    if query["y"] is not None:
        loss = -tensors["p"][0, query["y"]].log()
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
