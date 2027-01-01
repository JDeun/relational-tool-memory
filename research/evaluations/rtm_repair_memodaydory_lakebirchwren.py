"""Change the relative mass of wires while preserving the entire check prediction."""

import json

import rtm_repair_memodaydory_foxtailmeadowauk as first
import torch

SEEDS = range(446301001, 446301009)


def rows475(mask, tab):
    r = tab.view(len(tab), 10, 2, 4)
    neg = torch.where(mask[:, :, None, None], r.flip(2), r)
    return torch.stack((r, neg), 1).reshape(len(tab), 40, 4)


def remove475(cols, z):
    u, s, _ = torch.linalg.svd(cols, full_matrices=False)
    q = u * (s > 1.0e-12 * s[:, :1])[:, None, :]
    return z - (q @ (q.transpose(1, 2) @ z[:, :, None])).squeeze(2)


def write_b475(x, y, mask, tab, w, role):
    f = (first.equiv475(x, mask) - first.equiv475(y, mask)).sum(1).flatten(1)
    z = torch.tanh(4 * f @ w[:20])[:, None] * w[20:].tanh()[None]
    if role == "reverse":
        z = -z
    if role == "rotate":
        z = z.reshape_as(x).roll(1, 2).flatten(1)
    live = x.flatten(1)
    z = torch.where(live > 0, z, 0.0)
    b = live[:, :, None] * rows475(mask, tab)
    wires = torch.eye(10, dtype=x.dtype).repeat_interleave(2, 0).repeat(2, 1)
    both = torch.cat((b, live[:, :, None] * wires[None]), 2)
    q = remove475(b, z)
    fixed = remove475(both, z)
    scale = 0.9 / torch.cat((q, fixed), 1).abs().amax(1, keepdim=True).clamp_min(1.0)
    v = fixed if role == "fixed" else q
    return x * (1 + (v * scale).view_as(x))


def fit_b475(batch, coef):
    return first.fit_a475(batch, coef), *first.train475(
        batch, coef, write_b475, ("live", "output", "fixed")
    )


def research_b475(data, core, public, calls, coef, pred, errors, trained):
    earlier, fitted, diary = trained
    info, previous = first.research_a475(
        data, core, public, calls, coef, pred, errors, earlier
    )
    pred["one475"] = pred.pop("switch")
    pred["one_check475"] = pred.pop("switch_check")

    def extra(run, states, still, tm):
        for name, params in (
            ("fixed_b475", fitted["live"]),
            ("locked_b475", fitted["fixed"]),
        ):
            alt = run("fixed", params, record=True)
            pred[name] = alt[0]
            errors.append(first.close(alt[0][tm <= 0], still[0][tm <= 0]))
            base = still[2][tm == 0][:, :40].view(-1, 2, 10, 2)
            out = alt[2][tm == 0][:, :40].view_as(base)
            errors.append(first.close(base.sum((1, 3)), out.sum((1, 3))))

    return first.experiment475(
        data,
        public,
        calls,
        coef,
        pred,
        errors,
        info,
        previous,
        fitted,
        diary,
        write_b475,
        "plane",
        "b475",
        extra,
    )


def study(seeds):
    return first.run_study475(seeds, research_b475, fit_b475)


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
