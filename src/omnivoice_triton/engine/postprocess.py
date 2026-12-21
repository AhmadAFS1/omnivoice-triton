"""Audio decode and post-processing shared with the legacy generate path."""

from __future__ import annotations

from typing import Any

import numpy as np

from omnivoice_triton.models.base_runner import (
    _decode_audio_token_batch,
    _ensure_audio_batch,
    _trim_silence_edges_numpy,
)


def decode_tokens(
    model: Any, tokens: list[Any], *, max_batch_size: int
) -> list[np.ndarray]:
    """Decode ``[C, T]`` token tensors to ``(1, samples)`` float32 arrays."""
    from omnivoice.utils.audio import cross_fade_chunks

    return _decode_audio_token_batch(
        tokens,
        audio_tokenizer=model.audio_tokenizer,
        sampling_rate=model.sampling_rate,
        cross_fade_chunks=cross_fade_chunks,
        max_batch_size=max_batch_size,
    )


def postprocess_audio(
    audio: np.ndarray,
    *,
    ref_rms: float | None,
    postprocess_mode: str,
    sampling_rate: int,
) -> np.ndarray:
    """Upstream ``_post_process_audio`` with the fork's ``light`` mode; returns 1-D."""
    from omnivoice.utils.audio import fade_and_pad_audio, remove_silence

    processed = _ensure_audio_batch(audio)
    if postprocess_mode == "full":
        processed = remove_silence(
            processed, sampling_rate, mid_sil=500, lead_sil=100, trail_sil=100
        )
    elif postprocess_mode == "light":
        processed = _trim_silence_edges_numpy(
            processed,
            sampling_rate,
            lead_sil_ms=100,
            trail_sil_ms=100,
            silence_threshold_db=-50.0,
        )

    if ref_rms is not None and ref_rms < 0.1:
        processed = processed * ref_rms / 0.1
    elif ref_rms is None:
        peak = float(np.abs(processed).max()) if processed.size else 0.0
        if peak > 1e-6:
            processed = processed / peak * 0.5

    processed = fade_and_pad_audio(processed, sample_rate=sampling_rate)
    return np.asarray(processed, dtype=np.float32).squeeze(0)
