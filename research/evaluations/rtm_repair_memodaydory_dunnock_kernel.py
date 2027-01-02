"""DUNNOCK. Two value writes after the layer-zero depthwise convolution.

Query, key, decay and beta are shared. The unedited GDP pass also reads
two scalar unit impulses. Only the direct branch uses these responses.
The intervention itself updates the actual v tensor, runs to the token
before the second write, then inserts the closed-loop second value and
evaluates the modified sequence. Both candidate source roles are packed
in independent value coordinates and separated before output gating.
"""

from typing import NamedTuple

import torch
import torch.nn.functional as F
from rtm_repair_memodaydory_model import Dory
from rtm_repair_memodaydory_redhead_capture import boundaries
from rtm_repair_memodaydory_skylark_capture import ordered

PATH = "model.layers.0.mixer."


class Locations(NamedTuple):
    first: torch.Tensor
    h: torch.Tensor
    i: torch.Tensor
    j: torch.Tensor


class Inputs(NamedTuple):
    q: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
    g: torch.Tensor
    beta: torch.Tensor
    base: torch.Tensor
    impulses: torch.Tensor


class Tape(NamedTuple):
    inputs: Inputs
    locations: Locations
    gate: torch.Tensor
    weights: torch.Tensor
    residual: torch.Tensor
    h0: torch.Tensor


class Actual(NamedTuple):
    # The second axis always denotes physical A/B, independent of text order.
    read: torch.Tensor
    z: torch.Tensor
    targets: torch.Tensor
    common: bool
    exact: bool


def locations(mask):
    edges = boundaries(mask)
    first, h, i = ordered(edges)
    j = edges[torch.arange(len(first)), 1 - first, 0]
    return Locations(first, h, i, j)


class Tap(Dory):
    """Capture the z projection once, using the model's own mix()."""

    def linear(self, name, x):
        value = super().linear(name, x)
        if name == PATH + "z_proj":
            self.output_gate = F.silu(value)
        return value


def impulses(backend, loc, q, k, v, g, beta):
    # Value coordinates do not interact until the output gate and group norm.
    rows = torch.arange(len(v))
    units = v.new_zeros(*v.shape[:-1], 2)
    units[rows, loc.i, -1, :, 0] = 1
    units[rows, loc.j, -1, :, 1] = 1
    result = backend(q, k, torch.cat((v, units), -1), g, beta)
    base, signal = result.split((v.size(-1), 2), dim=-1)
    return Inputs(q, k, v, g, beta, base, signal)


def prepare(net, x, mask, weights):
    loc = locations(mask)
    captures = []

    def hook(q, k, v, g, beta):
        data = impulses(net.gdp, loc, q, k, v, g, beta)
        captures.append(data)
        return data.base

    tap = Tap(net.c, net.w, backend=hook)
    h0 = tap.layer(x, 0)
    (data,) = captures
    return Tape(data, loc, tap.output_gate, weights, torch.bmm(weights, x), h0)


def operands(data, loc):
    """All target differences use original values before either write."""
    rows = torch.arange(len(data.v))
    vh, vi, vj = (data.v[rows, pos, -1] for pos in (loc.h, loc.i, loc.j))
    role = torch.arange(2)
    signs = (2 * (loc.first[:, None] == role).to(vh.dtype) - 1)[..., None, None]
    return signs, vh[:, None], vi[:, None], vj[:, None]


def feedback(s, z, vi, vj):
    rms = (z.square().mean(-1, keepdim=True) + 1e-5).sqrt()
    return 0.5 * (vj - vi) * torch.tanh(s + z / rms)


def pack(pair):
    """[batch,source,head,width] to [batch,head,2*width]."""
    return pair.transpose(1, 2).flatten(-2)


def actual(backend, data, loc):
    """Run GDP on actual changed values, independent of unit-response data."""
    q, k, v, g, beta = data[:5]
    rows = torch.arange(len(v))
    s, vh, vi, vj = operands(data, loc)
    modified = torch.cat((v, v), dim=-1)
    modified[rows, loc.i, -1] = pack(vi + 0.5 * s * (vh - vi))
    # The second write may occur at a different position in each row.
    # No earlier output depends on that write. All first writes are included.
    stop = int(loc.j.max())
    prior = backend(
        q[:, :stop], k[:, :stop], modified[:, :stop], g[:, :stop], beta[:, :stop]
    )
    z = (
        prior[rows, loc.j - 1]
        .unflatten(-1, (2, v.size(-1)))
        .transpose(1, 2)
        .contiguous()
    )
    del prior
    modified[rows, loc.j, -1] = pack(vj + feedback(s, z, vi, vj))

    # Check first and second target slots in both arms, then all untouched
    # updates. Keep both source alternatives in identical batch dimensions.
    pair = modified.unflatten(-1, (2, v.size(-1)))
    vi_new = pair[rows, loc.i, -1].transpose(1, 2)
    vj_new = pair[rows, loc.j, -1].transpose(1, 2)
    exact = torch.equal(vi_new, vi + s * ((vh - vi) * 0.5)) and torch.equal(
        vj_new, vj + feedback(s, z, vi, vj)
    )
    target = torch.stack((vi_new, vj_new), dim=2)
    out = backend(q, k, modified, g, beta)
    read = out.unflatten(-1, (2, v.size(-1))).movedim(-2, 1)
    # Revert only the two designated slots before the exact comparison.
    # This is a scratch buffer distinct from the pristine projections.
    pair[rows, loc.i, -1] = vi.transpose(1, 2)
    pair[rows, loc.j, -1] = vj.transpose(1, 2)
    common = all(torch.equal(pair[..., role, :], v) for role in (0, 1))
    return Actual(read, z, target, common, exact)


def direct(data, loc, role):
    """Return dynamic, frozen and instantaneous-only pre-output readouts."""
    rows = torch.arange(len(data.base))
    signs, vh, vi, vj = operands(data, loc)
    sign = signs[:, role]
    vi, vj = vi[:, 0], vj[:, 0]
    first = 0.5 * sign * (vh[:, 0] - vi)
    response_i, response_j = data.impulses.unbind(-1)
    after_i = data.base + response_i[..., None] * first[:, None]
    z = after_i[rows, loc.j - 1]
    second = feedback(sign, z, vi, vj)
    fixed = feedback(sign, data.base[rows, loc.j - 1], vi, vj)
    folded = after_i + response_j[..., None] * second[:, None]
    frozen = after_i + response_j[..., None] * fixed[:, None]
    late = data.base.clone()
    late[rows, loc.i] = after_i[rows, loc.i]
    late[rows, loc.j] += response_j[rows, loc.j].unsqueeze(-1) * fixed
    return z, folded, frozen, late


def gated(net, tape, read):
    b, t, n, f = read.shape
    h = net.c["linear_num_key_heads"]
    out = read.reshape(b, t, n * f) * tape.gate
    grouped = net.norm(out.reshape(b, t, h, -1)).reshape(b, t, n * f)
    return grouped * net.w[PATH + "norm.weight"]


def pool(net, tape, read):
    """Commute only the final linear map with pooling, including its bias."""
    values = gated(net, tape, read)
    projected = net.linear(PATH + "out_proj", torch.bmm(tape.weights, values))
    bias = net.w.get(PATH + "out_proj.bias")
    if bias is not None:
        projected += (tape.weights.sum(-1, keepdim=True) - 1) * bias
    return tape.residual + projected


def scale(a, b):
    """Maximum absolute disagreement and reference magnitude per example."""
    return torch.stack(
        ((a - b).abs().flatten(1).amax(1), a.abs().flatten(1).amax(1)), 1
    )


def capture_paths(net, tape):
    """Gate and normalize independently after slicing out each source."""
    real = actual(net.gdp, tape.inputs, tape.locations)
    paths = {name: [] for name in ("native", "folded", "frozen", "late")}
    errors = []
    for role in (0, 1):
        z, folded, frozen, late = direct(tape.inputs, tape.locations, role)
        for name, value in zip(
            paths, (real.read[:, role], folded, frozen, late), strict=True
        ):
            paths[name].append(pool(net, tape, value))
        errors.append(
            torch.stack(
                (
                    scale(real.z[:, role], z),
                    scale(real.read[:, role], folded),
                    scale(paths["native"][-1], paths["folded"][-1]),
                ),
                1,
            )
        )
    return (
        {name: torch.stack(values, 1) for name, values in paths.items()},
        real,
        torch.stack(errors, 1).double(),
    )
