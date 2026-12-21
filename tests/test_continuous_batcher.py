"""ContinuousBatcher owner-thread contracts with a fake engine (CPU only)."""

from __future__ import annotations

import asyncio
import threading
import time
from concurrent.futures import Future
from types import SimpleNamespace

import numpy as np
import pytest
from omnivoice import OmniVoiceGenerationConfig

from omnivoice_triton.engine.engine import EngineConfig, EngineResult
from omnivoice_triton.engine.requests import PreparedRequest, SamplingParams
from omnivoice_triton.serving import (
    ContinuousBatcher,
    GenerationBatchKey,
    PendingGeneration,
    QueueFullError,
)


class FakeEngine:
    """Completes every request after ``steps_needed`` steps on the owner thread."""

    def __init__(self, model, config, *, steps_needed=2, fail_step=False):
        self.model = model
        self.config = config
        self.steps_needed = steps_needed
        self.fail_step = fail_step
        self.lock = threading.Lock()
        self.pending: list[tuple[PreparedRequest, Future]] = []
        self.active: list[tuple[PreparedRequest, Future, int]] = []
        self.step_threads: set[str] = set()
        self.warmed = False
        self.closed = False
        self.steps = 0

    def warm(self):
        self.warmed = True
        self.warm_thread = threading.current_thread().name

    def submit(self, request):
        future: Future = Future()
        with self.lock:
            self.pending.append((request, future))
        return future

    def cancel_queued(self, future):
        with self.lock:
            for item in list(self.pending):
                if item[1] is future:
                    self.pending.remove(item)
                    return True
        return False

    def has_work(self):
        with self.lock:
            return bool(self.pending or self.active)

    def snapshot(self):
        with self.lock:
            return {
                "pending_requests": len(self.pending),
                "active_requests": len(self.active),
            }

    def step(self):
        self.step_threads.add(threading.current_thread().name)
        self.steps += 1
        if self.fail_step:
            raise RuntimeError("synthetic step failure")
        with self.lock:
            for request, future in self.pending:
                if future.set_running_or_notify_cancel():
                    self.active.append((request, future, 0))
            self.pending.clear()
            remaining = []
            finished = []
            for request, future, step in self.active:
                step += 1
                if step >= self.steps_needed:
                    finished.append((request, future))
                else:
                    remaining.append((request, future, step))
            self.active = remaining
        for request, future in finished:
            future.set_result(
                EngineResult(
                    audio=np.zeros(240, dtype=np.float32),
                    queue_wait_ms=1.0,
                    generation_ms=2.0,
                    steps=self.steps_needed,
                    mean_active=1.5,
                    mean_packed_tokens=100.0,
                    target_tokens=request.target_len,
                    cond_tokens=request.cond_len,
                )
            )
        time.sleep(0.001)
        return len(self.active)

    def close(self):
        self.closed = True

    def fail_pending(self, exc):
        with self.lock:
            pending, self.pending = self.pending, []
        for _, future in pending:
            if future.set_running_or_notify_cancel():
                future.set_exception(exc)
        return len(pending)


def _fake_prepare(model, pending):
    import torch

    return PreparedRequest(
        request_id=pending.request_id,
        cond_ids=torch.full((2, 6), 9, dtype=torch.long),
        audio_mask=torch.ones(6, dtype=torch.bool),
        target_len=2,
        ref_len=2,
        sampling=SamplingParams(2, 2.0, 0.1, 5.0, 0.0, 0.0),
        schedule=[2, 2],
        ref_rms=None,
    )


def _pending(request_id: str, lane: str = "short_ref") -> PendingGeneration:
    config = OmniVoiceGenerationConfig(num_step=2)
    return PendingGeneration(
        request_id=request_id,
        mode="clone",
        text="Hello.",
        language="en",
        instruct=None,
        voice_clone_prompt=None,
        speed=None,
        duration=None,
        target_tokens=2,
        conditioning_tokens=4,
        max_sequence_length=6,
        batch_key=GenerationBatchKey(
            lane=lane,
            num_step=2,
            guidance_scale=2.0,
            t_shift=0.1,
            layer_penalty_factor=5.0,
            position_temperature=0.0,
            class_temperature=0.0,
            denoise=True,
            postprocess_mode="off",
            audio_chunk_duration=15.0,
            audio_chunk_threshold=30.0,
        ),
        generation_config=config,
    )


@pytest.fixture
def batcher():
    engines = []

    def factory(model, config):
        engine = FakeEngine(model, config)
        engines.append(engine)
        return engine

    faults: list[str] = []
    instance = ContinuousBatcher(
        SimpleNamespace(),
        engine_config=EngineConfig(cuda_graphs=False, store_tokens=64),
        engine_factory=factory,
        prepare=_fake_prepare,
        on_cuda_fault=faults.append,
        max_pending_requests=4,
    )
    instance.wait_ready(timeout_s=5)
    yield instance, engines[0], faults
    instance.close()


def test_engine_runs_on_owner_thread_and_completes(batcher):
    instance, engine, faults = batcher
    assert engine.warmed and engine.warm_thread == "omnivoice-batcher"
    result = instance.submit(_pending("a"))
    assert result.batch_target_tokens == 2
    assert result.batch_conditioning_tokens == 4
    assert result.generation_metrics["engine_steps"] == 2.0
    assert engine.step_threads == {"omnivoice-batcher"}
    assert faults == []


def test_async_waiters_share_steps(batcher):
    instance, engine, faults = batcher

    async def run():
        return await asyncio.gather(
            *(instance.submit_async(_pending(f"r{i}")) for i in range(3))
        )

    results = asyncio.run(run())
    assert len(results) == 3
    assert all(r.batch_requests >= 1 for r in results)
    assert faults == []


def test_long_lane_uses_legacy_generate(batcher):
    instance, engine, faults = batcher
    calls = []
    instance._model.generate = lambda **kwargs: (
        calls.append(kwargs) or [np.zeros(10, dtype=np.float32)]
    )
    instance._model.get_runtime_stage_metrics = lambda: {}
    result = instance.submit(_pending("long", lane="long_ref"))
    assert len(calls) == 1
    assert result.batch_requests == 1
    assert engine.steps == 0 or not engine.has_work()


def test_queue_bound_counts_engine_pending(batcher):
    instance, engine, faults = batcher
    # Block the owner thread with a GPU task so engine submissions queue up.
    release = threading.Event()
    started = threading.Event()

    def blocker():
        started.set()
        release.wait(5)

    t = threading.Thread(
        target=lambda: instance.run_on_gpu_thread(blocker, name="block")
    )
    t.start()
    started.wait(5)
    futures = []
    for i in range(4):
        futures.append(instance._enqueue_engine(_fake_prepare(None, _pending(f"q{i}"))))
    with pytest.raises(QueueFullError):
        instance._enqueue_engine(_fake_prepare(None, _pending("overflow")))
    release.set()
    t.join(5)
    for f in futures:
        f.result(timeout=5)


def test_step_failure_is_reported_and_worker_recovers():
    engines = []

    def factory(model, config):
        engine = FakeEngine(model, config, fail_step=True)
        engines.append(engine)
        return engine

    faults: list[str] = []
    instance = ContinuousBatcher(
        SimpleNamespace(),
        engine_config=EngineConfig(cuda_graphs=False, store_tokens=64),
        engine_factory=factory,
        prepare=_fake_prepare,
        on_cuda_fault=faults.append,
    )
    try:
        instance.wait_ready(timeout_s=5)
        engine = engines[0]
        future = instance._enqueue_engine(_fake_prepare(None, _pending("x")))
        deadline = time.time() + 5
        while engine.steps == 0 and time.time() < deadline:
            time.sleep(0.01)
        assert engine.steps >= 1
        # A non-CUDA failure does not poison the worker; GPU tasks still run.
        assert instance.run_on_gpu_thread(lambda: 7, name="probe") == 7
        assert faults == []
        assert not future.done()
    finally:
        instance.close()
        assert engines[0].closed
