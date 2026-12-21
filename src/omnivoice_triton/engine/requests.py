"""CPU-side preparation of one generation request for the continuous engine.

This reproduces upstream OmniVoice 0.1.4 ``_preprocess_all`` and
``_prepare_inference_inputs`` for a single item, producing CPU tensors so that
HTTP worker threads never touch CUDA.  Token construction is identical to the
upstream code (same tokenizer calls, same text normalisation, same style
tokens); the conditional sequence ends with ``target_len`` mask tokens and the
unconditional sequence is that same tail.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import torch

_SUPPORTED_UPSTREAM = ("0.1.4",)


def _upstream():
    from importlib.metadata import version

    installed = version("omnivoice")
    if installed not in _SUPPORTED_UPSTREAM:
        raise RuntimeError(
            "The continuous engine reproduces OmniVoice input construction and "
            f"is pinned to {_SUPPORTED_UPSTREAM}; installed {installed}."
        )
    from omnivoice.models import omnivoice as module

    return module


@dataclass(frozen=True)
class SamplingParams:
    """Per-request decoding parameters (upstream OmniVoiceGenerationConfig subset)."""

    num_step: int
    guidance_scale: float
    t_shift: float
    layer_penalty_factor: float
    position_temperature: float
    class_temperature: float


@dataclass
class PreparedRequest:
    """Everything the engine needs for one request, on CPU."""

    request_id: str
    cond_ids: torch.Tensor  # [C, L] int64; the last target_len columns are mask ids
    audio_mask: torch.Tensor  # [L] bool; True for reference audio and target tokens
    target_len: int
    ref_len: int
    sampling: SamplingParams
    schedule: list[int]
    ref_rms: float | None
    postprocess_mode: str = "off"
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def cond_len(self) -> int:
        return int(self.cond_ids.shape[-1])

    @property
    def packed_len(self) -> int:
        """Tokens this request contributes to one packed step (cond + uncond)."""
        return self.cond_len + self.target_len

    @property
    def num_codebooks(self) -> int:
        return int(self.cond_ids.shape[0])


def build_schedule(
    *, target_len: int, num_codebooks: int, num_step: int, t_shift: float
) -> list[int]:
    """Number of (codebook, position) slots unmasked at each step; upstream order."""
    if num_step <= 0:
        raise ValueError("num_step must be positive")
    timesteps = torch.linspace(0.0, 1.0, num_step + 2)
    timesteps = t_shift * timesteps / (1 + (t_shift - 1) * timesteps)
    timesteps = timesteps.tolist()
    total = int(target_len) * int(num_codebooks)
    remaining = total
    schedule: list[int] = []
    for step in range(num_step):
        if step == num_step - 1:
            count = remaining
        else:
            count = min(
                math.ceil(total * (timesteps[step + 1] - timesteps[step])), remaining
            )
        count = int(count)
        schedule.append(count)
        remaining -= count
    return schedule


def _resolve_instruct(upstream, instruct: str | None, text: str) -> str | None:
    if instruct is None:
        return None
    use_zh = bool(text and upstream._ZH_RE.search(text))
    return upstream._resolve_instruct(instruct, use_zh=use_zh)


def estimate_target_len(
    model: Any,
    *,
    text: str,
    ref_text: str | None,
    ref_len: int | None,
    speed: float | None,
    duration: float | None,
) -> int:
    """Upstream target-length estimate (``duration`` overrides ``speed``)."""
    frame_rate = int(model.audio_tokenizer.config.frame_rate)
    if duration is not None:
        return max(1, int(float(duration) * frame_rate))
    item_speed = float(speed) if speed is not None else 1.0
    return int(model._estimate_target_tokens(text, ref_text, ref_len, speed=item_speed))


def prepare_request(
    model: Any,
    *,
    request_id: str,
    text: str,
    language: str | None,
    instruct: str | None,
    voice_clone_prompt: Any | None,
    sampling: SamplingParams,
    denoise: bool = True,
    speed: float | None = None,
    duration: float | None = None,
    postprocess_mode: str = "off",
) -> PreparedRequest:
    """Build the conditional token block for one request on the CPU."""
    upstream = _upstream()
    config = model.config
    tokenizer = model.text_tokenizer
    num_codebooks = int(config.num_audio_codebook)
    mask_id = int(config.audio_mask_id)

    lang = upstream._resolve_language(language)
    instruct_value = _resolve_instruct(upstream, instruct, text)

    ref_text = None
    ref_tokens = None
    ref_rms = None
    if voice_clone_prompt is not None:
        ref_text = voice_clone_prompt.ref_text
        ref_tokens = voice_clone_prompt.ref_audio_tokens
        ref_rms = voice_clone_prompt.ref_rms
        if not isinstance(ref_tokens, torch.Tensor) or ref_tokens.ndim != 2:
            raise ValueError(
                "voice_clone_prompt.ref_audio_tokens must be a [C, T] tensor"
            )
        ref_tokens = ref_tokens.detach().to("cpu", torch.long)
        if ref_tokens.shape[0] != num_codebooks:
            raise ValueError("Reference audio tokens do not match the model codebooks")
    ref_len = int(ref_tokens.shape[-1]) if ref_tokens is not None else None

    target_len = estimate_target_len(
        model,
        text=text,
        ref_text=ref_text,
        ref_len=ref_len,
        speed=speed,
        duration=duration,
    )

    style_text = ""
    if denoise and ref_tokens is not None:
        style_text += "<|denoise|>"
    style_text += f"<|lang_start|>{lang if lang else 'None'}<|lang_end|>"
    instruct_str = instruct_value if instruct_value else "None"
    style_text += f"<|instruct_start|>{instruct_str}<|instruct_end|>"
    style_ids = tokenizer(style_text, return_tensors="pt").input_ids.to(torch.long)
    style_block = style_ids.repeat(num_codebooks, 1)  # [C, N1]

    full_text = upstream._combine_text(ref_text=ref_text, text=text)
    wrapped = f"<|text_start|>{full_text}<|text_end|>"
    text_ids = upstream._tokenize_with_nonverbal_tags(wrapped, tokenizer).to(torch.long)
    text_block = text_ids.repeat(num_codebooks, 1)  # [C, N2]

    target_block = torch.full((num_codebooks, target_len), mask_id, dtype=torch.long)
    parts = [style_block, text_block]
    if ref_tokens is not None:
        parts.append(ref_tokens)
    parts.append(target_block)
    cond_ids = torch.cat(parts, dim=1).contiguous()

    total = int(cond_ids.shape[1])
    audio_start = total - target_len - (ref_len or 0)
    audio_mask = torch.zeros(total, dtype=torch.bool)
    audio_mask[audio_start:] = True

    schedule = build_schedule(
        target_len=target_len,
        num_codebooks=num_codebooks,
        num_step=sampling.num_step,
        t_shift=sampling.t_shift,
    )
    return PreparedRequest(
        request_id=request_id,
        cond_ids=cond_ids,
        audio_mask=audio_mask,
        target_len=target_len,
        ref_len=ref_len or 0,
        sampling=sampling,
        schedule=schedule,
        ref_rms=ref_rms,
        postprocess_mode=postprocess_mode,
        metadata={"language": lang, "instruct": instruct_value, "text": text},
    )
