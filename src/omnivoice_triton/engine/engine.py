"""Continuous batching engine: admission, packed layout, one step, completion.

The engine owns a token *store* on the compute device.  Each admitted request
gets a contiguous region holding its conditional sequence; the target tail of
that region is shared by the conditional and unconditional views, so one
write-back per step updates both.  A step gathers every active sequence into a
packed row (optionally padded to a CUDA Graph bucket), runs the backbone,
applies the vectorised sampler, writes the newly unmasked tokens back and
retires finished requests to decoding and post-processing.

The engine has no thread of its own: a GPU owner thread calls :meth:`step`
while :meth:`has_work` is true.  ``submit`` is thread-safe.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from omnivoice_triton.engine.attention import select_attention
from omnivoice_triton.engine.packed_forward import PackedBackbone, StoreGatherForward
from omnivoice_triton.engine.postprocess import decode_tokens, postprocess_audio
from omnivoice_triton.engine.requests import PreparedRequest
from omnivoice_triton.engine.sampler import step_update

logger = logging.getLogger(__name__)


def make_buckets(max_tokens: int) -> tuple[int, ...]:
    """Packed-token graph buckets: 128-token steps to 2048, 256 to 4096, then 512.

    Finer buckets cost one more captured graph each (sharing a memory pool) and
    cut the padding a step runs on: a 537-token step pads to 640 instead of 768.
    """
    buckets: list[int] = []
    value = 128
    while value < max_tokens:
        buckets.append(value)
        value += 128 if value < 2048 else 256 if value < 4096 else 512
    buckets.append(int(max_tokens))
    return tuple(sorted(set(buckets)))


def make_kv_buckets(max_tokens: int) -> tuple[int, ...]:
    """Coarser key/value-row buckets: each (query, kv) bucket pair is one graph."""
    buckets: list[int] = []
    value = 1024
    while value < max_tokens:
        buckets.append(value)
        value += 1024 if value < 8192 else 2048
    buckets.append(int(max_tokens))
    return tuple(sorted(set(buckets)))


@dataclass(frozen=True)
class EngineConfig:
    """Serving-side limits for the continuous engine."""

    max_tokens_per_step: int = 4096
    max_active: int = 64
    max_sequence_len: int = 1024
    buckets: tuple[int, ...] = ()
    cuda_graphs: bool = True
    attention: str = "auto"
    store_tokens: int = 65536
    decode_batch_size: int = 8
    sampling_chunk_tokens: int = 2048
    postprocess_workers: int = 2
    fused_projections: bool = True
    fp8: bool = False
    prefix_cache_refresh: int = 0
    max_kv_tokens_per_step: int = 0
    triton_kernels: bool = True
    kv_buckets: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if self.max_tokens_per_step <= 0 or self.max_active <= 0:
            raise ValueError("max_tokens_per_step and max_active must be positive")
        if self.max_sequence_len <= 0 or self.store_tokens <= 0:
            raise ValueError("max_sequence_len and store_tokens must be positive")
        if self.prefix_cache_refresh < 0:
            raise ValueError("prefix_cache_refresh must be >= 0 (0 disables the cache)")
        kv_budget = self.max_kv_tokens_per_step
        if kv_budget <= 0:
            kv_budget = self.max_tokens_per_step * (
                4 if self.prefix_cache_refresh else 1
            )
        kv_budget = max(kv_budget, self.max_tokens_per_step)
        object.__setattr__(self, "max_kv_tokens_per_step", kv_budget)
        if self.prefix_cache_refresh:
            # Every slot of the token store also holds 28 layers of K/V (~115 KB
            # at fp16), so size it to the in-flight budget plus fragmentation room.
            object.__setattr__(
                self, "store_tokens", min(self.store_tokens, kv_budget + kv_budget // 2)
            )
        buckets = tuple(sorted({int(b) for b in self.buckets if int(b) > 0}))
        if not buckets:
            buckets = make_buckets(self.max_tokens_per_step)
        object.__setattr__(self, "buckets", buckets)
        if self.cuda_graphs and (not buckets or buckets[-1] < self.max_tokens_per_step):
            raise ValueError(
                "The largest CUDA Graph bucket must cover max_tokens_per_step"
            )
        kv_buckets = tuple(sorted({int(b) for b in self.kv_buckets if int(b) > 0}))
        if not kv_buckets:
            kv_buckets = make_kv_buckets(kv_budget)
        object.__setattr__(self, "kv_buckets", kv_buckets)
        if self.cuda_graphs and kv_buckets[-1] < kv_budget:
            raise ValueError(
                "The largest key/value bucket must cover max_kv_tokens_per_step"
            )

    @property
    def prefix_cache(self) -> bool:
        return self.prefix_cache_refresh > 0


@dataclass
class EngineResult:
    """Completed request: audio plus serving statistics."""

    audio: np.ndarray
    queue_wait_ms: float
    generation_ms: float
    steps: int
    mean_active: float
    mean_packed_tokens: float
    target_tokens: int
    cond_tokens: int


@dataclass
class _Active:
    request: PreparedRequest
    future: Future
    store_offset: int
    enqueued_at: float
    admitted_at: float
    deadline: float = 0.0
    step: int = 0
    active_sum: int = 0
    packed_sum: int = 0


@dataclass
class _Queued:
    request: PreparedRequest
    future: Future
    enqueued_at: float = field(default_factory=time.perf_counter)

    @property
    def deadline(self) -> float:
        wait_ms = self.request.metadata.get("deadline_ms") or 0.0
        return self.enqueued_at + max(0.0, float(wait_ms)) / 1000.0


class _FreeList:
    """First-fit allocator over ``[0, size)``."""

    def __init__(self, size: int) -> None:
        self.size = int(size)
        self._free: list[tuple[int, int]] = [(0, self.size)]

    def allocate(self, length: int) -> int | None:
        for index, (start, span) in enumerate(self._free):
            if span >= length:
                if span == length:
                    del self._free[index]
                else:
                    self._free[index] = (start + length, span - length)
                return start
        return None

    def release(self, start: int, length: int) -> None:
        self._free.append((start, length))
        self._free.sort()
        merged: list[tuple[int, int]] = []
        for item in self._free:
            if merged and merged[-1][0] + merged[-1][1] == item[0]:
                merged[-1] = (merged[-1][0], merged[-1][1] + item[1])
            else:
                merged.append(item)
        self._free = merged

    @property
    def free_tokens(self) -> int:
        return sum(span for _, span in self._free)


class ContinuousEngine:
    """Iteration-level scheduler and executor for OmniVoice requests."""

    def __init__(
        self,
        model: Any,
        config: EngineConfig | None = None,
        *,
        device: str | torch.device | None = None,
    ) -> None:
        self.model = model
        self.config = config or EngineConfig()
        self.device = (
            torch.device(device)
            if device is not None
            else model.audio_heads.weight.device
        )
        self.dtype = model.audio_heads.weight.dtype
        self.num_codebooks = int(model.config.num_audio_codebook)
        self.mask_id = int(model.config.audio_mask_id)
        self.sampling_rate = int(model.sampling_rate)

        attention = select_attention(
            self.device,
            self.dtype,
            heads=int(model.llm.config.num_attention_heads),
            kv_heads=int(model.llm.config.num_key_value_heads),
            head_dim=int(getattr(model.llm.config, "head_dim", 128)),
            preferred=self.config.attention,
        )
        projections = None
        if self.config.fused_projections or self.config.fp8:
            from omnivoice_triton.engine.linear import ProjectionPlan

            projections = ProjectionPlan(
                model, fuse=self.config.fused_projections, fp8=self.config.fp8
            )
        from omnivoice_triton.engine.kernels import select_ops

        ops = select_ops(self.device, self.dtype, enabled=self.config.triton_kernels)
        self.backbone = PackedBackbone(
            model, attention=attention, projections=projections, ops=ops
        )

        self.max_bucket = (
            self.config.buckets[-1]
            if self.config.cuda_graphs and self.config.buckets
            else self.config.max_tokens_per_step
        )
        # One shared pad slot: padded rows gather the same mask token (and park
        # their K/V there); gathers may repeat an index freely.
        self.pad_offset = int(self.config.store_tokens)
        width = self.pad_offset + 1
        self.store_ids = torch.full(
            (self.num_codebooks, width),
            self.mask_id,
            dtype=torch.long,
            device=self.device,
        )
        self.store_audio_mask = torch.zeros(width, dtype=torch.bool, device=self.device)
        self.store_audio_mask[self.pad_offset :] = True
        self.store_width = width
        self._allocator = _FreeList(self.config.store_tokens)
        # Two sequences per request plus padding split into max_sequence_len pieces.
        pad_pieces = -(-self.max_bucket // self.config.max_sequence_len) + 1
        self.max_sequences = 2 * self.config.max_active + pad_pieces
        self.k_store = self.v_store = None
        if self.config.prefix_cache:
            layers = int(model.llm.config.num_hidden_layers)
            kv_heads = int(model.llm.config.num_key_value_heads)
            head_dim = int(getattr(model.llm.config, "head_dim", 128))
            shape = (layers, width, kv_heads, head_dim)
            self.k_store = torch.zeros(shape, dtype=self.dtype, device=self.device)
            self.v_store = torch.zeros(shape, dtype=self.dtype, device=self.device)
        self.forward = StoreGatherForward(
            self.backbone,
            store_ids=self.store_ids,
            store_audio_mask=self.store_audio_mask,
            max_sequences=self.max_sequences,
            max_seqlen=self.config.max_sequence_len,
            cuda_graphs=self.config.cuda_graphs,
            k_store=self.k_store,
            v_store=self.v_store,
            max_bucket=self.max_bucket,
            pad_slot=self.pad_offset,
        )

        self._lock = threading.Lock()
        self._pending: deque[_Queued] = deque()
        self._active: list[_Active] = []
        self._executor = ThreadPoolExecutor(
            max_workers=max(1, self.config.postprocess_workers),
            thread_name_prefix="omnivoice-engine-post",
        )
        self.steps_run = 0
        self.completed = 0
        self.failed = 0
        # 0: advance every admitted request at every step (stock behaviour).
        self.step_tokens = int(os.environ.get("OMNIVOICE_ENGINE_STEP_TOKENS", "0"))

    # ------------------------------------------------------------------ queue
    def submit(self, request: PreparedRequest) -> Future:
        """Queue a prepared request; the future resolves to an EngineResult."""
        if request.num_codebooks != self.num_codebooks:
            raise ValueError("Request codebooks do not match the model")
        if request.cond_len > self.config.max_sequence_len:
            raise ValueError(
                f"Request sequence of {request.cond_len} tokens exceeds the engine "
                f"limit of {self.config.max_sequence_len}"
            )
        if request.packed_len > self.config.max_tokens_per_step:
            raise ValueError("Request exceeds the per-step token budget")
        if (
            request.target_len <= 0
            or len(request.schedule) != request.sampling.num_step
        ):
            raise ValueError("Invalid request schedule")
        future: Future = Future()
        with self._lock:
            self._pending.append(_Queued(request=request, future=future))
        return future

    def cancel_queued(self, future: Future) -> bool:
        """Drop a request that has not been admitted yet."""
        with self._lock:
            for item in list(self._pending):
                if item.future is future:
                    self._pending.remove(item)
                    return True
        return False

    def has_work(self) -> bool:
        with self._lock:
            return bool(self._pending) or bool(self._active)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            active_tokens = sum(a.request.packed_len for a in self._active)
            oldest = (
                max(0.0, time.perf_counter() - self._pending[0].enqueued_at) * 1000.0
                if self._pending
                else 0.0
            )
            return {
                "pending_requests": len(self._pending),
                "active_requests": len(self._active),
                "active_packed_tokens": active_tokens,
                "active_query_tokens": sum(self._query_cost(a) for a in self._active),
                "prefix_cache_refresh": self.config.prefix_cache_refresh,
                "oldest_pending_ms": oldest,
                "steps_run": self.steps_run,
                "completed": self.completed,
                "failed": self.failed,
                "free_store_tokens": self._allocator.free_tokens,
                "forward": self.forward.metrics(),
                "attention": self.backbone.attention.name,
                "fused_ops": self.backbone.ops.name,
                "projections": (
                    self.backbone.projections.metrics()
                    if self.backbone.projections is not None
                    else None
                ),
            }

    def warm(self, buckets: tuple[int, ...] | None = None) -> int:
        """Capture CUDA Graphs ahead of traffic (GPU owner thread only)."""
        if not self.forward.cuda_graphs:
            return 0
        captured = 0
        with torch.inference_mode():
            for bucket in buckets or self.config.buckets:
                if bucket > self.config.max_tokens_per_step:
                    continue
                if not self.forward.uses_kv_store:
                    self.forward.capture(int(bucket))
                    captured += 1
                    continue
                # Key rows are bounded by max_kv_tokens_per_step and, per request,
                # (prefix + 2 targets) against 2 targets of queries: capture the
                # plausible pairs so live traffic does not stall on captures.
                for kv_bucket in self.config.kv_buckets:
                    if (
                        bucket
                        <= kv_bucket
                        <= min(self.config.max_kv_tokens_per_step, 8 * bucket)
                    ):
                        self.forward.capture(int(bucket), int(kv_bucket))
                        captured += 1
        return captured

    def fail_pending(self, exc: BaseException) -> int:
        """Fail every queued request (used after a CUDA fault)."""
        with self._lock:
            pending = list(self._pending)
            self._pending.clear()
        for item in pending:
            if item.future.set_running_or_notify_cancel():
                item.future.set_exception(exc)
        return len(pending)

    def close(self) -> None:
        error = RuntimeError("Engine is shutting down.")
        with self._lock:
            pending = list(self._pending)
            self._pending.clear()
            active = list(self._active)
            self._active.clear()
        for item in pending:
            if item.future.set_running_or_notify_cancel():
                item.future.set_exception(error)
        for item in active:
            # Admitted futures are already running; a running future accepts the
            # exception directly.
            if not item.future.done():
                item.future.set_exception(error)
        self._executor.shutdown(wait=True)
        self.forward.clear()

    # --------------------------------------------------------------- admission
    def _region_len(self, request: PreparedRequest) -> int:
        """Store slots per request: cond tokens, plus uncond K/V slots with cache."""
        if self.config.prefix_cache:
            return request.cond_len + request.target_len
        return request.cond_len

    def _is_full_step(self, item: _Active) -> bool:
        """Whether the prefix is recomputed (and re-cached) at this item's next step."""
        refresh = self.config.prefix_cache_refresh
        return refresh <= 0 or item.step % refresh == 0

    def _query_cost(self, item: _Active) -> int:
        """Packed query rows this item contributes at its next step."""
        if self._is_full_step(item):
            return item.request.packed_len
        return 2 * item.request.target_len

    def _admit_locked(self) -> None:
        query_use = sum(self._query_cost(a) for a in self._active)
        kv_use = sum(a.request.packed_len for a in self._active)
        by_deadline = self.step_tokens > 0
        if by_deadline and len(self._pending) > 1:
            ordered = sorted(self._pending, key=lambda q: (q.deadline, q.enqueued_at))
            self._pending.clear()
            self._pending.extend(ordered)
        while self._pending and len(self._active) < self.config.max_active:
            item = self._pending[0]
            request = item.request
            # Deadline mode enforces token budgets on each subset in step().
            # Only store and slot limits apply at admission.
            if not by_deadline:
                if query_use + request.packed_len > self.config.max_tokens_per_step:
                    break
                if kv_use + request.packed_len > self.config.max_kv_tokens_per_step:
                    break
            if item.future.cancelled():
                self._pending.popleft()
                continue
            region = self._region_len(request)
            offset = self._allocator.allocate(region)
            if offset is None:
                break
            if not item.future.set_running_or_notify_cancel():
                self._allocator.release(offset, region)
                self._pending.popleft()
                continue
            self._pending.popleft()
            self.store_ids[:, offset : offset + request.cond_len].copy_(
                request.cond_ids.to(self.device, non_blocking=True)
            )
            self.store_audio_mask[offset : offset + request.cond_len].copy_(
                request.audio_mask.to(self.device, non_blocking=True)
            )
            self._active.append(
                _Active(
                    request=request,
                    future=item.future,
                    store_offset=offset,
                    enqueued_at=item.enqueued_at,
                    admitted_at=time.perf_counter(),
                    deadline=item.deadline,
                )
            )
            query_use += request.packed_len
            kv_use += request.packed_len

    def _bucket_for(self, total: int) -> int:
        if self.forward.cuda_graphs:
            for bucket in self.config.buckets:
                if bucket >= total:
                    return bucket
        return total

    def _kv_bucket_for(self, total: int) -> int:
        if self.forward.cuda_graphs:
            for bucket in self.config.kv_buckets:
                if bucket >= total:
                    return bucket
        return total

    # -------------------------------------------------------------------- step
    def step(self) -> int:
        """Run one decoding step for every active request; returns active count."""
        with self._lock:
            self._admit_locked()
            active = list(self._active)
        if not active:
            return 0
        if self.step_tokens > 0:
            active = self._most_urgent(active)
        try:
            with torch.inference_mode():
                self._step(active)
        except Exception as exc:
            self._fail_active(exc)
            raise
        return len(self._active)

    def _most_urgent(self, active: list[_Active]) -> list[_Active]:
        """The requests due first, up to about ``step_tokens`` packed query rows."""
        chosen: list[_Active] = []
        query_use = kv_use = 0
        for item in sorted(active, key=lambda a: (a.deadline, a.enqueued_at)):
            cost = self._query_cost(item)
            kv = item.request.packed_len
            if chosen and (
                query_use >= self.step_tokens
                or query_use + cost > self.config.max_tokens_per_step
                or kv_use + kv > self.config.max_kv_tokens_per_step
            ):
                break
            chosen.append(item)
            query_use += cost
            kv_use += kv
        return chosen

    def _step(self, active: list[_Active]) -> None:
        device = self.device
        n = len(active)
        cache = self.config.prefix_cache
        q_lengths: list[int] = []
        kv_lengths: list[int] = []
        gather_parts: list[np.ndarray] = []
        pos_parts: list[np.ndarray] = []
        write_parts: list[np.ndarray] = []
        kv_gather_parts: list[np.ndarray] = []
        cond_target_start = np.zeros(n, dtype=np.int64)
        uncond_start = np.zeros(n, dtype=np.int64)
        store_target_start = np.zeros(n, dtype=np.int64)
        target_lens = np.zeros(n, dtype=np.int64)
        offset = 0
        for i, item in enumerate(active):
            req = item.request
            cond_len, target_len, base = req.cond_len, req.target_len, item.store_offset
            prefix_len = cond_len - target_len
            target_slot = base + prefix_len
            uncond_slot = base + cond_len  # K/V-only slots (prefix cache)
            full = self._is_full_step(item)
            if full:
                # Conditional rows: style + text + reference + target.
                gather_parts.append(np.arange(base, base + cond_len, dtype=np.int64))
                pos_parts.append(np.arange(cond_len, dtype=np.int64))
                write_parts.append(np.arange(base, base + cond_len, dtype=np.int64))
                cond_target_start[i] = offset + prefix_len
                q_lengths.append(cond_len)
                offset += cond_len
            else:
                # Only the target rows are recomputed; prefix K/V come from the store.
                gather_parts.append(
                    np.arange(target_slot, target_slot + target_len, dtype=np.int64)
                )
                pos_parts.append(np.arange(prefix_len, cond_len, dtype=np.int64))
                write_parts.append(
                    np.arange(target_slot, target_slot + target_len, dtype=np.int64)
                )
                cond_target_start[i] = offset
                q_lengths.append(target_len)
                offset += target_len
            kv_gather_parts.append(np.arange(base, base + cond_len, dtype=np.int64))
            kv_lengths.append(cond_len)
            # Unconditional rows: the target alone, positions restart at zero.
            gather_parts.append(
                np.arange(target_slot, target_slot + target_len, dtype=np.int64)
            )
            pos_parts.append(np.arange(target_len, dtype=np.int64))
            if cache:
                write_parts.append(
                    np.arange(uncond_slot, uncond_slot + target_len, dtype=np.int64)
                )
                kv_gather_parts.append(
                    np.arange(uncond_slot, uncond_slot + target_len, dtype=np.int64)
                )
            else:
                write_parts.append(
                    np.arange(target_slot, target_slot + target_len, dtype=np.int64)
                )
                kv_gather_parts.append(
                    np.arange(target_slot, target_slot + target_len, dtype=np.int64)
                )
            kv_lengths.append(target_len)
            uncond_start[i] = offset
            q_lengths.append(target_len)
            offset += target_len
            store_target_start[i] = target_slot
            target_lens[i] = target_len
        total = offset
        bucket = self._bucket_for(total)
        pad = bucket - total
        pad_pieces: list[int] = []
        if pad > 0:
            gather_parts.append(np.full(pad, self.pad_offset, dtype=np.int64))
            write_parts.append(np.full(pad, self.pad_offset, dtype=np.int64))
            # Padding is attention-isolated dummy work; keep each piece within the
            # kernel's max sequence length so no row is left uncomputed.
            remaining = pad
            while remaining > 0:
                piece = min(remaining, self.config.max_sequence_len)
                pad_pieces.append(piece)
                pos_parts.append(np.arange(piece, dtype=np.int64))
                q_lengths.append(piece)
                remaining -= piece
        if len(q_lengths) > self.max_sequences:
            raise RuntimeError("Packed step has more sequences than the engine allows")
        cu = np.full(self.max_sequences + 1, bucket, dtype=np.int32)
        cu[0] = 0
        cu[1 : 1 + len(q_lengths)] = np.cumsum(q_lengths, dtype=np.int64)
        if self.forward.cuda_graphs:
            max_seqlen = min(bucket, self.config.max_sequence_len)
        else:
            max_seqlen = int(max(q_lengths))

        gather = torch.from_numpy(np.concatenate(gather_parts)).to(device)
        positions = torch.from_numpy(np.concatenate(pos_parts)).to(device)
        cu_seqlens = torch.from_numpy(cu).to(device)
        kv_kwargs: dict[str, Any] = {}
        if self.forward.uses_kv_store:
            kv_total = int(sum(kv_lengths))
            # The padded query sequence (if any) needs a key sequence of its own;
            # leftover key rows beyond the listed sequences belong to a
            # zero-query sequence and are never read.
            kv_bucket = self._kv_bucket_for(kv_total + len(pad_pieces))
            if pad_pieces:
                # One key row per padded query piece; leftover rows form a
                # zero-query sequence that is never read.
                kv_gather_parts.append(
                    np.full(kv_bucket - kv_total, self.pad_offset, dtype=np.int64)
                )
                kv_lengths.extend([1] * len(pad_pieces))
            elif kv_bucket > kv_total:
                kv_gather_parts.append(
                    np.full(kv_bucket - kv_total, self.pad_offset, dtype=np.int64)
                )
            cu_k = np.full(self.max_sequences + 1, kv_bucket, dtype=np.int32)
            cu_k[0] = 0
            cu_k[1 : 1 + len(kv_lengths)] = np.cumsum(kv_lengths, dtype=np.int64)
            if self.forward.cuda_graphs:
                max_k = min(kv_bucket, self.config.max_sequence_len)
            else:
                max_k = int(max(kv_lengths))
            kv_kwargs = {
                "kv_write": torch.from_numpy(np.concatenate(write_parts)).to(device),
                "kv_gather": torch.from_numpy(np.concatenate(kv_gather_parts)).to(
                    device
                ),
                "cu_k": torch.from_numpy(cu_k).to(device),
                "max_k": max_k,
                "kv_bucket": kv_bucket,
            }
        logits = self.forward(
            gather, positions, cu_seqlens, max_seqlen, bucket, **kv_kwargs
        )

        t_max = int(target_lens.max())
        chunk = max(1, self.config.sampling_chunk_tokens // max(1, t_max))
        for start in range(0, n, chunk):
            stop = min(n, start + chunk)
            self._sample_chunk(
                active[start:stop],
                logits,
                cond_target_start[start:stop],
                uncond_start[start:stop],
                store_target_start[start:stop],
                target_lens[start:stop],
                bucket,
            )

        finished: list[_Active] = []
        remaining: list[_Active] = []
        for item in active:
            item.step += 1
            item.active_sum += n
            item.packed_sum += total
            if item.step >= item.request.sampling.num_step:
                finished.append(item)
            else:
                remaining.append(item)
        self.steps_run += 1
        with self._lock:
            # Only this thread admits work. Preserve requests that did not
            # advance in this step alongside those that still need more steps.
            stepped = {id(item) for item in active}
            waiting = [a for a in self._active if id(a) not in stepped]
            self._active = waiting + remaining
        if finished:
            self._complete(finished)

    def _sample_chunk(
        self,
        items: list[_Active],
        logits: torch.Tensor,
        cond_target_start: np.ndarray,
        uncond_start: np.ndarray,
        store_target_start: np.ndarray,
        target_lens: np.ndarray,
        bucket: int,
    ) -> None:
        device = self.device
        t_max = int(target_lens.max())
        ar = np.arange(t_max, dtype=np.int64)[None, :]
        valid_np = ar < target_lens[:, None]
        pad_packed = bucket - 1
        pad_store = self.pad_offset
        c_idx = np.where(valid_np, cond_target_start[:, None] + ar, pad_packed)
        u_idx = np.where(valid_np, uncond_start[:, None] + ar, pad_packed)
        s_idx = np.where(valid_np, store_target_start[:, None] + ar, pad_store)

        c_idx_t = torch.from_numpy(c_idx).to(device)
        u_idx_t = torch.from_numpy(u_idx).to(device)
        s_idx_t = torch.from_numpy(s_idx).to(device)
        valid = torch.from_numpy(valid_np).to(device)

        cond_logits = logits[c_idx_t].permute(0, 2, 1, 3)  # [n, C, Tmax, V]
        uncond_logits = logits[u_idx_t].permute(0, 2, 1, 3)
        current = self.store_ids[:, s_idx_t].permute(1, 0, 2)  # [n, C, Tmax]

        counts = torch.tensor(
            [it.request.schedule[it.step] for it in items], dtype=torch.long
        )
        params = [it.request.sampling for it in items]
        update = step_update(
            cond_logits=cond_logits,
            uncond_logits=uncond_logits,
            current_tokens=current,
            valid=valid,
            unmask_counts=counts.to(device),
            guidance_scale=torch.tensor(
                [p.guidance_scale for p in params], dtype=torch.float32
            ),
            class_temperature=torch.tensor(
                [p.class_temperature for p in params], dtype=torch.float32
            ),
            position_temperature=torch.tensor(
                [p.position_temperature for p in params], dtype=torch.float32
            ),
            layer_penalty_factor=torch.tensor(
                [p.layer_penalty_factor for p in params], dtype=torch.float32
            ),
            mask_id=self.mask_id,
        )

        # Write every real target slot back (unchanged slots keep their value).
        codebooks = np.arange(self.num_codebooks, dtype=np.int64)
        flat_store = (
            codebooks[None, :, None] * self.store_width + s_idx[:, None, :]
        )  # [n, C, Tmax]
        valid_full = np.broadcast_to(valid_np[:, None, :], flat_store.shape)
        flat_store_valid = torch.from_numpy(
            np.ascontiguousarray(flat_store[valid_full])
        ).to(device)
        flat_new = torch.from_numpy(np.flatnonzero(valid_full)).to(device)
        self.store_ids.view(-1)[flat_store_valid] = update.new_tokens.reshape(-1)[
            flat_new
        ]

    # -------------------------------------------------------------- completion
    def _complete(self, finished: list[_Active]) -> None:
        tokens: list[torch.Tensor] = []
        for item in finished:
            req = item.request
            start = item.store_offset + req.cond_len - req.target_len
            tokens.append(self.store_ids[:, start : start + req.target_len].clone())
        decoded_at = time.perf_counter()
        try:
            audios = decode_tokens(
                self.model, tokens, max_batch_size=self.config.decode_batch_size
            )
        finally:
            with self._lock:
                for item in finished:
                    self._allocator.release(
                        item.store_offset, self._region_len(item.request)
                    )
        for item, audio in zip(finished, audios, strict=True):
            self._executor.submit(self._finish_one, item, audio, decoded_at)

    def _finish_one(self, item: _Active, audio: np.ndarray, decoded_at: float) -> None:
        req = item.request
        try:
            processed = postprocess_audio(
                audio,
                ref_rms=req.ref_rms,
                postprocess_mode=req.postprocess_mode,
                sampling_rate=self.sampling_rate,
            )
            steps = max(1, item.step)
            result = EngineResult(
                audio=processed,
                queue_wait_ms=(item.admitted_at - item.enqueued_at) * 1000.0,
                generation_ms=(time.perf_counter() - item.admitted_at) * 1000.0,
                steps=item.step,
                mean_active=item.active_sum / steps,
                mean_packed_tokens=item.packed_sum / steps,
                target_tokens=req.target_len,
                cond_tokens=req.cond_len,
            )
        except Exception as exc:  # pragma: no cover - surfaced through the future
            self.failed += 1
            if not item.future.done():
                item.future.set_exception(exc)
            return
        self.completed += 1
        if not item.future.done():
            item.future.set_result(result)

    def _fail_active(self, exc: BaseException) -> None:
        with self._lock:
            active = list(self._active)
            self._active.clear()
            for item in active:
                self._allocator.release(
                    item.store_offset, self._region_len(item.request)
                )
        self.failed += len(active)
        for item in active:
            if not item.future.done():
                item.future.set_exception(exc)
