"""Projection execution for the packed backbone: fused QKV / gate-up and FP8.

``ProjectionPlan`` pre-concatenates each layer's q/k/v and gate/up weights so a
step issues 5 GEMMs per layer instead of 7 (identical math, one output column
per original row).  ``Fp8Linear`` optionally runs those GEMMs in FP8 (e4m3,
dynamic per-tensor activation scale, static per-tensor weight scale) through
``torch._scaled_mm``; this changes rounding and is gated by the quality screen.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import torch

logger = logging.getLogger(__name__)

_E4M3_MAX = 448.0


def _fp8_supported(device: torch.device) -> bool:
    if device.type != "cuda" or not hasattr(torch, "_scaled_mm"):
        return False
    major, minor = torch.cuda.get_device_capability(device)
    return (major, minor) >= (8, 9)


class Fp8Linear:
    """``y = x @ W^T`` in FP8 with per-tensor scales; falls back to fp16 on error."""

    def __init__(self, weight: torch.Tensor) -> None:
        # weight: [N, K] fp16/bf16 on CUDA.  cuBLASLt needs N and K multiples of
        # 16; the 8,200-wide audio head is zero-padded to 8,208 and sliced back.
        self.out_dtype = weight.dtype
        self.in_features = int(weight.shape[1])
        self.out_features = int(weight.shape[0])
        if self.in_features % 16:
            raise ValueError("FP8 projections need in_features divisible by 16")
        padded_out = (self.out_features + 15) // 16 * 16
        w = weight.detach().float()
        if padded_out != self.out_features:
            w = torch.cat(
                [w, w.new_zeros(padded_out - self.out_features, self.in_features)],
                dim=0,
            )
        amax = w.abs().amax().clamp(min=1e-12)
        self.weight_scale = (amax / _E4M3_MAX).to(torch.float32)
        self.weight_fp8 = (
            (w / self.weight_scale).clamp(-_E4M3_MAX, _E4M3_MAX).to(torch.float8_e4m3fn)
        )
        # _scaled_mm wants the second operand column-major: W^T with shape [K, N].
        self.weight_fp8_t = self.weight_fp8.t()
        self.padded_out = padded_out

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        amax = x.detach().abs().amax().float().clamp(min=1e-12)
        x_scale = (amax / _E4M3_MAX).to(torch.float32)
        x_fp8 = (
            (x.float() / x_scale).clamp(-_E4M3_MAX, _E4M3_MAX).to(torch.float8_e4m3fn)
        )
        rows = x_fp8.shape[0]
        pad_rows = (-rows) % 16
        if pad_rows:
            x_fp8 = torch.cat([x_fp8, x_fp8.new_zeros(pad_rows, x_fp8.shape[1])], dim=0)
        out = torch._scaled_mm(
            x_fp8,
            self.weight_fp8_t,
            scale_a=x_scale,
            scale_b=self.weight_scale,
            out_dtype=self.out_dtype,
            use_fast_accum=True,
        )
        if pad_rows or self.padded_out != self.out_features:
            out = out[:rows, : self.out_features]
        return out


def fp8_self_test(
    device: torch.device, dtype: torch.dtype, *, tolerance: float = 0.08
) -> str | None:
    """Return None when FP8 GEMM works here, else the reason it is unavailable."""
    if not _fp8_supported(device):
        return "FP8 GEMM needs a CUDA device with compute capability >= 8.9"
    try:
        g = torch.Generator(device="cpu").manual_seed(7)
        w = (torch.randn(3072, 1024, generator=g) * 0.02).to(device=device, dtype=dtype)
        x = torch.randn(300, 1024, generator=g).to(device=device, dtype=dtype)
        got = Fp8Linear(w)(x).float()
        expected = (x @ w.t()).float()
        torch.cuda.synchronize()
        rel = ((got - expected).norm() / expected.norm().clamp(min=1e-6)).item()
        if not torch.isfinite(got).all() or rel > tolerance:
            return f"FP8 GEMM relative error {rel:.3f} exceeds {tolerance}"
    except Exception as exc:  # pragma: no cover - depends on the GPU build
        return f"FP8 GEMM failed: {exc}"
    return None


@dataclass
class LayerProjections:
    qkv: Any  # callable [T, H] -> [T, (nh + 2*nkv) * hd]
    o: Any
    gate_up: Any  # callable [T, H] -> [T, 2 * I]
    down: Any


class _Fp16Linear:
    def __init__(self, weight: torch.Tensor) -> None:
        self.weight = weight

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.linear(x, self.weight)


class ProjectionPlan:
    """Per-layer projection callables (fused where possible, FP8 optional)."""

    def __init__(self, model: Any, *, fuse: bool = True, fp8: bool = False) -> None:
        llm = model.llm
        device = model.audio_heads.weight.device
        self.fuse = bool(fuse)
        self.fp8 = bool(fp8)
        self.fp8_reason: str | None = None
        if self.fp8:
            self.fp8_reason = fp8_self_test(device, model.audio_heads.weight.dtype)
            if self.fp8_reason is not None:
                logger.warning("FP8 projections disabled: %s", self.fp8_reason)
                self.fp8 = False
        make = Fp8Linear if self.fp8 else _Fp16Linear
        self.layers: list[LayerProjections] = []
        for layer in llm.layers:
            attn, mlp = layer.self_attn, layer.mlp
            if self.fuse:
                qkv_w = torch.cat(
                    [attn.q_proj.weight, attn.k_proj.weight, attn.v_proj.weight], dim=0
                )
                gate_up_w = torch.cat([mlp.gate_proj.weight, mlp.up_proj.weight], dim=0)
                self.layers.append(
                    LayerProjections(
                        qkv=make(qkv_w.contiguous()),
                        o=make(attn.o_proj.weight),
                        gate_up=make(gate_up_w.contiguous()),
                        down=make(mlp.down_proj.weight),
                    )
                )
            else:
                q, k, v = (
                    make(attn.q_proj.weight),
                    make(attn.k_proj.weight),
                    make(attn.v_proj.weight),
                )
                gate, up = make(mlp.gate_proj.weight), make(mlp.up_proj.weight)
                self.layers.append(
                    LayerProjections(
                        qkv=lambda x, q=q, k=k, v=v: torch.cat(
                            [q(x), k(x), v(x)], dim=-1
                        ),
                        o=make(attn.o_proj.weight),
                        gate_up=lambda x, gate=gate, up=up: torch.cat(
                            [gate(x), up(x)], dim=-1
                        ),
                        down=make(mlp.down_proj.weight),
                    )
                )
        self.audio_heads = make(model.audio_heads.weight)

    def metrics(self) -> dict[str, Any]:
        return {
            "fused_projections": self.fuse,
            "fp8": self.fp8,
            "fp8_reason": self.fp8_reason,
        }
