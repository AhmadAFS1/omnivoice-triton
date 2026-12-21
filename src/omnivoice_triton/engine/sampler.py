"""Vectorised iterative-decoding update for a batch of active requests.

The math is upstream OmniVoice 0.1.4 ``_generate_iterative`` applied to every
request at once:

1. guided log-probabilities ``log_softmax(c + g * (c - u))`` with the mask id
   suppressed,
2. greedy (or temperature-sampled) token prediction and its confidence,
3. codebook ``layer_penalty`` and optional Gumbel position noise,
4. already-unmasked slots and padding set to ``-inf``,
5. the ``k`` highest-scoring masked slots of each request are unmasked.

Positions are padded to the longest target in the batch; padded slots never
win.  Step 5 uses a descending sort instead of ``torch.topk`` so every request
can have its own ``k``; the chosen set is identical except for exact ties.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class StepUpdate:
    """Result of one vectorised step."""

    new_tokens: torch.Tensor  # [N, C, Tmax] int64; padded columns unspecified
    selected: torch.Tensor  # [N, C, Tmax] bool; slots newly unmasked this step


def _filter_top_k(log_probs: torch.Tensor, ratio: float = 0.1) -> torch.Tensor:
    k = math.ceil(ratio * log_probs.shape[-1])
    values, indices = log_probs.topk(k, dim=-1)
    filtered = torch.full_like(log_probs, float("-inf"))
    filtered.scatter_(-1, indices, values)
    return filtered


def _gumbel_noise(like: torch.Tensor) -> torch.Tensor:
    u = torch.rand_like(like)
    return -torch.log(-torch.log(u + 1e-10) + 1e-10)


def guided_log_probs(
    cond_logits: torch.Tensor,
    uncond_logits: torch.Tensor,
    guidance_scale: torch.Tensor,
    mask_id: int,
) -> torch.Tensor:
    """Upstream classifier-free guidance on float32 logits ``[N, C, T, V]``."""
    cond = F.log_softmax(cond_logits, dim=-1)
    if bool((guidance_scale != 0).any()):
        uncond = F.log_softmax(uncond_logits, dim=-1)
        scale = guidance_scale.view(-1, 1, 1, 1)
        log_probs = torch.log_softmax(cond + scale * (cond - uncond), dim=-1)
    else:
        log_probs = cond
    log_probs[..., mask_id] = float("-inf")
    return log_probs


def step_update(
    *,
    cond_logits: torch.Tensor,
    uncond_logits: torch.Tensor,
    current_tokens: torch.Tensor,
    valid: torch.Tensor,
    unmask_counts: torch.Tensor,
    guidance_scale: torch.Tensor,
    class_temperature: torch.Tensor,
    position_temperature: torch.Tensor,
    layer_penalty_factor: torch.Tensor,
    mask_id: int,
) -> StepUpdate:
    """Apply one decoding step to ``N`` requests.

    Args:
        cond_logits: ``[N, C, Tmax, V]`` conditional target logits (any float dtype).
        uncond_logits: ``[N, C, Tmax, V]`` unconditional target logits.
        current_tokens: ``[N, C, Tmax]`` int64 current target tokens (mask id where
            still masked).
        valid: ``[N, Tmax]`` bool, True for real (non-padded) target positions.
        unmask_counts: ``[N]`` int64 slots to unmask this step per request.
        guidance_scale, class_temperature, position_temperature,
        layer_penalty_factor: ``[N]`` float32 per-request parameters.
        mask_id: the audio mask token id.
    """
    if cond_logits.ndim != 4 or cond_logits.shape != uncond_logits.shape:
        raise ValueError("Expected matching [N, C, T, V] logits")
    n, c, t, v = cond_logits.shape
    device = cond_logits.device

    log_probs = guided_log_probs(
        cond_logits.to(torch.float32),
        uncond_logits.to(torch.float32),
        guidance_scale.to(device=device, dtype=torch.float32),
        mask_id,
    )

    class_temp = class_temperature.to(device=device, dtype=torch.float32)
    pred_tokens = log_probs.argmax(dim=-1)
    if bool((class_temp > 0).any()):
        safe_temp = torch.where(class_temp > 0, class_temp, torch.ones_like(class_temp))
        filtered = _filter_top_k(log_probs, ratio=0.1)
        noisy = filtered / safe_temp.view(-1, 1, 1, 1) + _gumbel_noise(filtered)
        sampled = noisy.argmax(dim=-1)
        pred_tokens = torch.where((class_temp > 0).view(-1, 1, 1), sampled, pred_tokens)
    confidence = log_probs.max(dim=-1).values  # [N, C, T]

    layer_ids = torch.arange(c, device=device, dtype=torch.float32).view(1, -1, 1)
    penalty = layer_penalty_factor.to(device=device, dtype=torch.float32).view(-1, 1, 1)
    scores = confidence - layer_ids * penalty

    pos_temp = position_temperature.to(device=device, dtype=torch.float32)
    if bool((pos_temp > 0).any()):
        safe_temp = torch.where(pos_temp > 0, pos_temp, torch.ones_like(pos_temp))
        noisy = scores / safe_temp.view(-1, 1, 1) + _gumbel_noise(scores)
        scores = torch.where((pos_temp > 0).view(-1, 1, 1), noisy, scores)

    blocked = (current_tokens != mask_id) | (~valid).view(n, 1, t)
    scores = scores.masked_fill(blocked, float("-inf"))

    flat = scores.reshape(n, c * t)
    _, order = torch.sort(flat, dim=1, descending=True)
    ranks = torch.arange(c * t, device=device).view(1, -1)
    take = ranks < unmask_counts.to(device=device, dtype=torch.long).view(-1, 1)
    selected = torch.zeros_like(take)
    selected.scatter_(1, order, take)
    selected &= flat > float("-inf")
    selected = selected.view(n, c, t)

    new_tokens = torch.where(selected, pred_tokens, current_tokens)
    return StepUpdate(new_tokens=new_tokens, selected=selected)
