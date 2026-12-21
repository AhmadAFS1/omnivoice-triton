"""Continuous (iteration-level) batching engine for OmniVoice.

Every active request contributes two variable-length sequences to one packed
transformer forward per decoding step: its conditional sequence (style + text +
reference audio + target) and its unconditional sequence (target only).  No row
padding is computed, requests join and leave the batch between steps, and the
per-step token update is vectorised across requests.
"""

from omnivoice_triton.engine.requests import (
    PreparedRequest,
    SamplingParams,
    build_schedule,
    prepare_request,
)

__all__ = [
    "PreparedRequest",
    "SamplingParams",
    "build_schedule",
    "prepare_request",
]
