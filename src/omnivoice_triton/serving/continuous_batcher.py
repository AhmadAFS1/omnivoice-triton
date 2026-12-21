"""GPU owner thread that drives the continuous engine.

``ContinuousBatcher`` keeps the single-CUDA-owner contract of
``GenerationBatcher``: its thread builds the engine, captures CUDA Graphs,
steps the engine, runs prompt-encoding tasks between steps and still executes
legacy merged batches for requests the engine does not handle (long texts that
need chunked generation).  HTTP waiters never block a thread.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future
from typing import Any

import anyio
import torch

from omnivoice_triton.engine.engine import ContinuousEngine, EngineConfig, EngineResult
from omnivoice_triton.engine.requests import (
    PreparedRequest,
    SamplingParams,
    prepare_request,
)
from omnivoice_triton.serving.batching import (
    BatchedGenerationResult,
    CudaFaultError,
    GenerationBatcher,
    PendingGeneration,
    QueueFullError,
    _cleanup_cuda_after_gpu_failure,
    _describe_fault,
    _release_failure_frames,
    is_cuda_fault,
)

logger = logging.getLogger(__name__)


def prepare_pending(model: Any, pending: PendingGeneration) -> PreparedRequest:
    """Convert an API request into engine inputs (CPU only)."""
    config = pending.generation_config
    sampling = SamplingParams(
        num_step=int(config.num_step),
        guidance_scale=float(config.guidance_scale),
        t_shift=float(config.t_shift),
        layer_penalty_factor=float(config.layer_penalty_factor),
        position_temperature=float(config.position_temperature),
        class_temperature=float(config.class_temperature),
    )
    postprocess_mode = str(
        getattr(
            config, "postprocess_mode", "full" if config.postprocess_output else "off"
        )
    )
    prepared = prepare_request(
        model,
        request_id=pending.request_id,
        text=pending.text,
        language=pending.language,
        instruct=pending.instruct,
        voice_clone_prompt=pending.voice_clone_prompt,
        sampling=sampling,
        denoise=bool(config.denoise),
        speed=pending.speed,
        duration=pending.duration,
        postprocess_mode=postprocess_mode,
    )
    prepared.metadata["deadline_ms"] = getattr(config, "deadline_ms", None)
    return prepared


def engine_handles(pending: PendingGeneration) -> bool:
    """Short-lane requests run on the engine; chunked long texts use generate()."""
    return not pending.batch_key.lane.startswith("long")


class ContinuousBatcher(GenerationBatcher):
    """GenerationBatcher whose owner thread steps a ContinuousEngine."""

    def __init__(
        self,
        model: Any,
        *,
        engine_config: EngineConfig | None = None,
        engine_factory: Callable[[Any, EngineConfig], Any] | None = None,
        prepare: Callable[[Any, PendingGeneration], PreparedRequest] | None = None,
        warm_graphs: bool = True,
        **kwargs: Any,
    ) -> None:
        self.engine_config = engine_config or EngineConfig()
        self._engine_factory = engine_factory or (lambda m, c: ContinuousEngine(m, c))
        self._prepare_fn = prepare or prepare_pending
        self._warm_graphs = bool(warm_graphs)
        self._engine: Any | None = None
        self._engine_ready = threading.Event()
        self._engine_error: BaseException | None = None
        self._engine_submitted = 0
        self.last_step_ms = 0.0
        self.peak_vram_gb = 0.0
        super().__init__(model, **kwargs)

    # ------------------------------------------------------------- lifecycle
    @property
    def engine(self) -> Any | None:
        return self._engine

    def wait_ready(self, timeout_s: float | None = None) -> None:
        if not self._engine_ready.wait(timeout=timeout_s):
            raise RuntimeError("Continuous engine did not start in time.")
        if self._engine_error is not None:
            raise RuntimeError(
                f"Continuous engine failed to start: {self._engine_error}"
            )

    def _start_engine(self) -> bool:
        try:
            engine = self._engine_factory(self._model, self.engine_config)
            if self._warm_graphs:
                engine.warm()
            self._engine = engine
        except (
            BaseException
        ) as exc:  # pragma: no cover - startup failures end the worker
            logger.exception("Continuous engine failed to start")
            self._engine_error = exc
            self._engine_ready.set()
            self._mark_cuda_fault(_describe_fault(exc, "engine startup"))
            return False
        self._engine_ready.set()
        return True

    def _engine_has_work(self) -> bool:
        engine = self._engine
        return engine is not None and engine.has_work()

    def _run(self) -> None:
        if not self._start_engine():
            return
        engine = self._engine
        assert engine is not None
        while True:
            batch: list[PendingGeneration] = []
            with self._condition:
                while (
                    not self._pending
                    and not self._tasks
                    and not self._closed
                    and not engine.has_work()
                ):
                    self._condition.wait()
                if self._closed and not self._pending and not self._tasks:
                    break
                other_work = bool(self._pending) or engine.has_work()
                run_task = bool(self._tasks) and not (
                    other_work and self._last_ran_task
                )
                task = self._tasks.popleft() if run_task else None
                if task is not None and not task.future.set_running_or_notify_cancel():
                    continue
                self._last_ran_task = task is not None
                if task is None and self._pending:
                    if self.collect_ms > 0 and not engine.has_work():
                        self._condition.wait(timeout=self.collect_ms / 1000.0)
                    batch = self._select_batch_locked()

            if task is not None:
                self._execute_task(task)
                continue
            if batch:
                self._execute_batch(batch)
                continue
            self._step_engine(engine)
        engine.close()

    def _step_engine(self, engine: Any) -> None:
        started = time.perf_counter()
        try:
            engine.step()
        except Exception as exc:
            logger.exception("Continuous engine step failed")
            _release_failure_frames(exc)
            if is_cuda_fault(exc):
                reason = _describe_fault(exc, "engine step")
                self._mark_cuda_fault(reason)
                # Queued engine requests would otherwise wait forever.
                engine.fail_pending(CudaFaultError(reason))
            else:
                _cleanup_cuda_after_gpu_failure(self._model, "failed engine step")
            return
        self.last_step_ms = (time.perf_counter() - started) * 1000.0
        if torch.cuda.is_available():
            self.peak_vram_gb = torch.cuda.max_memory_allocated() / 1024**3

    def close(self, timeout_s: float = 5.0) -> bool:
        engine = self._engine
        if engine is not None:
            # Fail queued engine work now; the owner thread clears GPU state on exit.
            with self._condition:
                self._closed = True
                self._condition.notify_all()
        return super().close(timeout_s=timeout_s)

    # ------------------------------------------------------------ submission
    def queue_snapshot(self) -> dict[str, Any]:
        snapshot = super().queue_snapshot()
        engine = self._engine
        if engine is not None:
            info = engine.snapshot()
            snapshot["engine_pending_requests"] = info.get("pending_requests", 0)
            snapshot["engine_active_requests"] = info.get("active_requests", 0)
            snapshot["engine_active_packed_tokens"] = info.get(
                "active_packed_tokens", 0
            )
            snapshot["engine_oldest_pending_ms"] = info.get("oldest_pending_ms", 0.0)
            snapshot["engine_last_step_ms"] = self.last_step_ms
            snapshot["engine"] = info
        return snapshot

    def _enqueue_engine(self, prepared: PreparedRequest) -> Future:
        engine = self._engine
        with self._condition:
            self._raise_if_unavailable_locked()
            if engine is None:
                raise RuntimeError("Continuous engine is not ready.")
            queued = engine.snapshot().get("pending_requests", 0)
            if len(self._pending) + queued >= self.max_pending_requests:
                raise QueueFullError(
                    "Generation queue is full; retry on available capacity."
                )
            future = engine.submit(prepared)
            self._engine_submitted += 1
            self._condition.notify()
        return future

    def _to_batched_result(
        self, pending: PendingGeneration, result: EngineResult
    ) -> BatchedGenerationResult:
        return BatchedGenerationResult(
            audio=result.audio,
            queue_wait_ms=result.queue_wait_ms,
            batch_exec_ms=result.generation_ms,
            batch_requests=max(1, round(result.mean_active)),
            batch_target_tokens=result.target_tokens,
            batch_conditioning_tokens=max(0, result.cond_tokens - result.target_tokens),
            batch_max_sequence_length=result.cond_tokens,
            peak_vram_gb=self.peak_vram_gb,
            gpu_metrics=None,
            generation_metrics={
                "engine_steps": float(result.steps),
                "engine_mean_active": float(result.mean_active),
                "engine_mean_packed_tokens": float(result.mean_packed_tokens),
                "iterative_generate_ms": float(result.generation_ms),
                "generate_total_ms": float(result.generation_ms),
            },
        )

    def submit(self, request: PendingGeneration) -> BatchedGenerationResult:
        self.wait_ready()
        if not engine_handles(request):
            return super().submit(request)
        prepared = self._prepare_fn(self._model, request)
        future = self._enqueue_engine(prepared)
        return self._to_batched_result(request, future.result())

    async def submit_async(self, request: PendingGeneration) -> BatchedGenerationResult:
        await anyio.to_thread.run_sync(self.wait_ready)
        if not engine_handles(request):
            return await super().submit_async(request)
        prepared = await anyio.to_thread.run_sync(
            self._prepare_fn, self._model, request
        )
        future = self._enqueue_engine(prepared)
        try:
            result = await asyncio.wrap_future(future)
        except asyncio.CancelledError:
            engine = self._engine
            if engine is not None and engine.cancel_queued(future):
                future.cancel()
            raise
        return self._to_batched_result(request, result)
