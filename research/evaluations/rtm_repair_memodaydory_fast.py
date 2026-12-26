"""Inference-only Dory2 gated delta product, from zero state per sequence.

Channels are already projected and convolved. The only nonlinearities on
the supplied gates are exp(log_g) once per token and no further transform
on beta. The caller applies the output gate and grouped normalization.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _scan(
    Q,
    K,
    V,
    LOG_G,
    BETA,
    OUT,
    length,
    STEPS: tl.constexpr,
    GROUPS: tl.constexpr,
    HEADS: tl.constexpr,
    KEY: tl.constexpr,
    VALUE: tl.constexpr,
    ROWS: tl.constexpr,
    SCALE: tl.constexpr,
):
    # One warp owns independent rows of the value-by-key state. Keep the
    # complete key axis in each program, including for the residual read.
    stream = tl.program_id(0)
    head = stream % HEADS
    group = head // (HEADS // GROUPS)
    start = (stream // HEADS).to(tl.int64) * length
    row = tl.program_id(1) * ROWS + tl.arange(0, ROWS)
    col = tl.arange(0, KEY)
    state = tl.zeros((ROWS, KEY), dtype=tl.float32)

    for t in range(length):
        token = start + t
        decay = tl.exp(tl.load(LOG_G + token * HEADS + head).to(tl.float32))
        state = state * decay
        for j in tl.static_range(STEPS):
            step = token * STEPS + j
            key_offset = (step * GROUPS + group) * KEY
            source = step * HEADS + head
            key = tl.load(K + key_offset + col).to(tl.float32)
            key = key / tl.sqrt(tl.sum(key * key, axis=0) + 1.0e-6)
            value = tl.load(V + source * VALUE + row).to(tl.float32)
            rate = tl.load(BETA + source).to(tl.float32)
            predicted = tl.sum(state * key[None, :], axis=1)
            residual = rate * (value - predicted)
            state = state + residual[:, None] * key[None, :]

        query = tl.load(Q + (token * GROUPS + group) * KEY + col).to(tl.float32)
        query = query / tl.sqrt(tl.sum(query * query, axis=0) + 1.0e-6)
        result = tl.sum(state * query[None, :], axis=1) * SCALE
        tl.store(OUT + (token * HEADS + head) * VALUE + row, result)


@torch.no_grad()
def fast(q, k, v, log_g, beta):
    """Scan [B,T,Hk,K] queries with step-major keys, values and write rates.

    k [B,T,M,Hk,K], v [B,T,M,Hv,V], log_g [B,T,Hv], beta [B,T,M,Hv].
    Accept mixed BF16/FP32 inputs and return FP32 [B,T,Hv,V].
    """
    tensors = (q, k, v, log_g, beta)
    if not q.is_cuda or any(
        x.device != q.device or x.dtype not in (torch.float32, torch.bfloat16)
        for x in tensors
    ):
        raise ValueError("Expected BF16 or FP32 tensors on one CUDA device")
    if q.ndim != 4 or k.ndim != 5 or v.ndim != 5:
        raise ValueError("Expected four query axes and five key/value axes")
    batch, length, groups, width = q.shape
    steps = k.shape[2]
    heads, value = v.shape[-2:]
    if (
        (steps, groups, heads, width, value) != (3, 8, 96, 64, 32)
        or k.shape != (batch, length, steps, groups, width)
        or v.shape != (batch, length, steps, heads, value)
        or log_g.shape != (batch, length, heads)
        or beta.shape != (batch, length, steps, heads)
    ):
        raise ValueError(
            "Expected aligned Dory2 projections with M=3, Hk=8, Hv=96, K=64, V=32"
        )
    output = torch.empty(
        (batch, length, heads, value), dtype=torch.float32, device=q.device
    )
    if not batch or not length:
        return output
    rows = 8
    with torch.cuda.device(q.device):
        _scan[(batch * heads, value // rows)](
            *(x.contiguous() for x in tensors),
            output,
            length,
            STEPS=steps,
            GROUPS=groups,
            HEADS=heads,
            KEY=width,
            VALUE=value,
            ROWS=rows,
            SCALE=width**-0.5,
            num_warps=1,
            num_stages=1,
            enable_fp_fusion=False,
        )
    return output
