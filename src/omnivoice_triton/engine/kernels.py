"""Fused element-wise operators for the packed forward (CUDA via Triton).

The torch versions are the reference used on CPU and in tests; on CUDA the
fork's Triton RMSNorm / fused add+RMSNorm / SwiGLU kernels and a packed-layout
rotary kernel replace 30-plus small launches per layer with four.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Callable

import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """transformers Qwen3RMSNorm: float32 statistics, weight applied in input dtype."""
    input_dtype = x.dtype
    h = x.to(torch.float32)
    variance = h.pow(2).mean(-1, keepdim=True)
    h = h * torch.rsqrt(variance + eps)
    return weight * h.to(input_dtype)


def add_rms_norm(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float
):
    """``residual = x + residual; return rms_norm(residual), residual``."""
    residual = residual + x
    return rms_norm(residual, weight, eps), residual


def swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return F.silu(gate) * up


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """RoPE on ``[T, heads, head_dim]`` with ``[T, head_dim]`` tables."""
    return (x * cos[:, None, :]) + (_rotate_half(x) * sin[:, None, :])


@dataclass
class FusedOps:
    """The operator set used by ``PackedBackbone``."""

    name: str
    rms_norm: Callable[..., torch.Tensor]
    add_rms_norm: Callable[..., tuple[torch.Tensor, torch.Tensor]]
    swiglu: Callable[..., torch.Tensor]
    rope: Callable[..., torch.Tensor]


TORCH_OPS = FusedOps("torch", rms_norm, add_rms_norm, swiglu, rope)


def _triton_ops() -> FusedOps:
    import triton
    import triton.language as tl

    from omnivoice_triton.kernels.fused_norm_residual import triton_fused_add_rms_norm
    from omnivoice_triton.kernels.rms_norm import triton_rms_norm
    from omnivoice_triton.kernels.swiglu import triton_swiglu_forward

    @triton.jit
    def _rope_kernel(
        X, COS, SIN, OUT, H: tl.constexpr, D: tl.constexpr, HALF: tl.constexpr
    ):
        # One program per (token, head); the cos/sin row belongs to the token.
        pid = tl.program_id(0)
        token = pid // H
        offs = tl.arange(0, HALF)
        base = pid * D
        x1 = tl.load(X + base + offs).to(tl.float32)
        x2 = tl.load(X + base + HALF + offs).to(tl.float32)
        c1 = tl.load(COS + token * D + offs).to(tl.float32)
        c2 = tl.load(COS + token * D + HALF + offs).to(tl.float32)
        s1 = tl.load(SIN + token * D + offs).to(tl.float32)
        s2 = tl.load(SIN + token * D + HALF + offs).to(tl.float32)
        # rotate_half(x) = [-x2, x1]
        o1 = x1 * c1 - x2 * s1
        o2 = x2 * c2 + x1 * s2
        tl.store(OUT + base + offs, o1.to(OUT.dtype.element_ty))
        tl.store(OUT + base + HALF + offs, o2.to(OUT.dtype.element_ty))

    def triton_rope(
        x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        t, h, d = x.shape
        x = x.contiguous()
        out = torch.empty_like(x)
        _rope_kernel[(t * h,)](
            x, cos.contiguous(), sin.contiguous(), out, H=h, D=d, HALF=d // 2
        )
        return out

    def rms(x, weight, eps):
        return triton_rms_norm(x, weight, eps)

    def add_rms(x, residual, weight, eps):
        return triton_fused_add_rms_norm(x, residual, weight, eps)

    return FusedOps("triton", rms, add_rms, triton_swiglu_forward, triton_rope)


def select_ops(
    device: torch.device, dtype: torch.dtype, *, enabled: bool = True
) -> FusedOps:
    """Triton kernels on CUDA fp16/bf16 when they pass a self-test; torch otherwise."""
    if (
        not enabled
        or device.type != "cuda"
        or dtype not in (torch.float16, torch.bfloat16)
    ):
        return TORCH_OPS
    try:
        ops = _triton_ops()
        g = torch.Generator(device="cpu").manual_seed(3)
        x = torch.randn(300, 16, 128, generator=g).to(device=device, dtype=dtype)
        h = torch.randn(300, 1024, generator=g).to(device=device, dtype=dtype)
        r = torch.randn(300, 1024, generator=g).to(device=device, dtype=dtype)
        w = (1 + 0.1 * torch.randn(1024, generator=g)).to(device=device, dtype=dtype)
        wh = (1 + 0.1 * torch.randn(128, generator=g)).to(device=device, dtype=dtype)
        cos = torch.cos(torch.randn(300, 128, generator=g)).to(
            device=device, dtype=dtype
        )
        sin = torch.sin(torch.randn(300, 128, generator=g)).to(
            device=device, dtype=dtype
        )
        gate = torch.randn(300, 3072, generator=g).to(device=device, dtype=dtype)
        up = torch.randn(300, 3072, generator=g).to(device=device, dtype=dtype)
        checks = [
            (ops.rms_norm(h, w, 1e-6), rms_norm(h, w, 1e-6)),
            (ops.rms_norm(x, wh, 1e-6), rms_norm(x, wh, 1e-6)),
            (ops.rope(x, cos, sin), rope(x, cos, sin)),
            (ops.swiglu(gate, up), swiglu(gate, up)),
        ]
        a_n, a_r = ops.add_rms_norm(h, r, w, 1e-6)
        b_n, b_r = add_rms_norm(h, r, w, 1e-6)
        checks += [(a_n, b_n), (a_r, b_r)]
        torch.cuda.synchronize()
        for got, expected in checks:
            err = (got.float() - expected.float()).abs().max().item()
            scale = expected.float().abs().max().item() + 1e-6
            if not torch.isfinite(got).all() or err > 2e-2 * scale:
                raise RuntimeError(f"fused op mismatch {err:.3e} vs scale {scale:.3e}")
        logger.info("Fused Triton element-wise kernels selected")
        return ops
    except Exception as exc:
        logger.warning("Fused Triton kernels unavailable (%s); using torch ops", exc)
        return TORCH_OPS
