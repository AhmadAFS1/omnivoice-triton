"""Variable-length (packed) self-attention backends.

Queries are ``[Q_total, heads, head_dim]`` and keys/values are
``[KV_total, kv_heads, head_dim]``; ``cu_seqlens_q`` / ``cu_seqlens_k`` delimit
the sequences on each side (the same number of sequences, possibly different
lengths: a sequence's keys may include cached prefix rows its queries do not
recompute).  Attention never crosses a sequence boundary and is bidirectional
inside one.  The CUDA backend is PyTorch's built-in FlashAttention varlen
kernel; a padded SDPA backend is exact and runs anywhere.
"""

from __future__ import annotations

import logging
from typing import Protocol

import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)


class VarlenAttention(Protocol):
    name: str

    def __call__(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        cu_seqlens_k: torch.Tensor,
        max_seqlen_q: int,
        max_seqlen_k: int,
        scale: float,
    ) -> torch.Tensor: ...


def _expand_kv(x: torch.Tensor, groups: int) -> torch.Tensor:
    if groups == 1:
        return x
    t, h, d = x.shape
    return x[:, :, None, :].expand(t, h, groups, d).reshape(t, h * groups, d)


class PaddedSdpaAttention:
    """Exact reference: one SDPA call per sequence (no cross-sequence mixing)."""

    name = "sdpa_padded"

    def __call__(
        self,
        query,
        key,
        value,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        scale,
    ):
        groups = query.shape[1] // key.shape[1]
        key = _expand_kv(key, groups)
        value = _expand_kv(value, groups)
        bq = cu_seqlens_q.tolist()
        bk = cu_seqlens_k.tolist()
        out = torch.empty_like(query)
        for qs, qe, ks, ke in zip(bq[:-1], bq[1:], bk[:-1], bk[1:]):
            if qe <= qs:
                continue
            q = query[qs:qe].transpose(0, 1).unsqueeze(0)
            k = key[ks:ke].transpose(0, 1).unsqueeze(0)
            v = value[ks:ke].transpose(0, 1).unsqueeze(0)
            o = F.scaled_dot_product_attention(q, k, v, scale=scale)
            out[qs:qe] = o[0].transpose(0, 1)
        return out


class BlockDiagonalSdpaAttention:
    """Dense block-diagonal mask in one SDPA call; graph-capturable fallback."""

    name = "sdpa_blockdiag"

    def __call__(
        self,
        query,
        key,
        value,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        scale,
    ):
        groups = query.shape[1] // key.shape[1]
        key = _expand_kv(key, groups)
        value = _expand_kv(value, groups)
        pos_q = torch.arange(query.shape[0], device=query.device)
        pos_k = torch.arange(key.shape[0], device=key.device)
        seq_q = torch.searchsorted(cu_seqlens_q[1:], pos_q, right=True)
        seq_k = torch.searchsorted(cu_seqlens_k[1:], pos_k, right=True)
        mask = seq_q[:, None] == seq_k[None, :]
        q = query.transpose(0, 1).unsqueeze(0)
        k = key.transpose(0, 1).unsqueeze(0)
        v = value.transpose(0, 1).unsqueeze(0)
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=scale)
        return o[0].transpose(0, 1)


class FlashVarlenAttention:
    """PyTorch's built-in FlashAttention-2 varlen kernel (CUDA, fp16/bf16)."""

    name = "flash_varlen"

    def __init__(self, *, expand_kv_heads: bool = False) -> None:
        self.expand_kv_heads = expand_kv_heads

    def __call__(
        self,
        query,
        key,
        value,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        scale,
    ):
        if self.expand_kv_heads:
            groups = query.shape[1] // key.shape[1]
            key = _expand_kv(key, groups).contiguous()
            value = _expand_kv(value, groups).contiguous()
        out = torch.ops.aten._flash_attention_forward(
            query,
            key,
            value,
            cu_seqlens_q,
            cu_seqlens_k,
            int(max_seqlen_q),
            int(max_seqlen_k),
            0.0,
            False,
            False,
            scale=float(scale),
        )
        return out[0]


def _random_case(device, dtype, heads, kv_heads, head_dim):
    q_lengths = [37, 1, 128, 64, 0, 5]
    prefix = [0, 10, 300, 0, 0, 7]
    k_lengths = [q + p for q, p in zip(q_lengths, prefix)]
    cu_q = torch.tensor(
        [0] + torch.tensor(q_lengths).cumsum(0).tolist(),
        dtype=torch.int32,
        device=device,
    )
    cu_k = torch.tensor(
        [0] + torch.tensor(k_lengths).cumsum(0).tolist(),
        dtype=torch.int32,
        device=device,
    )
    g = torch.Generator(device="cpu").manual_seed(1234)
    q = torch.randn(sum(q_lengths), heads, head_dim, generator=g).to(
        device=device, dtype=dtype
    )
    k = torch.randn(sum(k_lengths), kv_heads, head_dim, generator=g).to(
        device=device, dtype=dtype
    )
    v = torch.randn(sum(k_lengths), kv_heads, head_dim, generator=g).to(
        device=device, dtype=dtype
    )
    return q, k, v, cu_q, cu_k, max(q_lengths), max(k_lengths)


def select_attention(
    device: torch.device | str,
    dtype: torch.dtype,
    *,
    heads: int,
    kv_heads: int,
    head_dim: int,
    preferred: str = "auto",
    tolerance: float = 2e-2,
) -> VarlenAttention:
    """Pick the fastest backend that reproduces the exact reference on this device."""
    device = torch.device(device)
    reference = PaddedSdpaAttention()
    if preferred == "sdpa_padded":
        return reference
    if preferred == "sdpa_blockdiag":
        return BlockDiagonalSdpaAttention()
    if device.type != "cuda" or dtype not in (torch.float16, torch.bfloat16):
        if preferred == "flash_varlen":
            raise RuntimeError("flash_varlen requires CUDA and fp16/bf16")
        return BlockDiagonalSdpaAttention() if device.type == "cuda" else reference

    q, k, v, cu_q, cu_k, max_q, max_k = _random_case(
        device, dtype, heads, kv_heads, head_dim
    )
    scale = head_dim**-0.5
    expected = reference(q, k, v, cu_q, cu_k, max_q, max_k, scale).float()
    candidates = [
        FlashVarlenAttention(expand_kv_heads=False),
        FlashVarlenAttention(expand_kv_heads=True),
    ]
    for candidate in candidates:
        try:
            got = candidate(q, k, v, cu_q, cu_k, max_q, max_k, scale).float()
            torch.cuda.synchronize()
        except Exception as exc:  # pragma: no cover - depends on the GPU build
            logger.info("Attention backend %s unavailable: %s", candidate.name, exc)
            continue
        error = (got - expected).abs().max().item()
        if torch.isfinite(got).all() and error <= tolerance:
            logger.info(
                "Attention backend %s selected (expand_kv_heads=%s, max_abs_err=%.2e)",
                candidate.name,
                candidate.expand_kv_heads,
                error,
            )
            return candidate
        logger.info(
            "Attention backend %s rejected (expand_kv_heads=%s, max_abs_err=%.2e)",
            candidate.name,
            candidate.expand_kv_heads,
            error,
        )
    if preferred == "flash_varlen":
        raise RuntimeError("flash_varlen attention failed its self-test on this GPU")
    logger.warning("Falling back to block-diagonal SDPA attention")
    return BlockDiagonalSdpaAttention()
