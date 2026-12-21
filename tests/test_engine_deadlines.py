"""Deadline ordering and hard budgets for admission and stepping."""

import time
from types import SimpleNamespace

import pytest

engine_module = pytest.importorskip("omnivoice_triton.engine.engine")


def request(target, prefix=150, deadline_ms=None, steps=12):
    return SimpleNamespace(
        target_len=target,
        cond_len=prefix + target,
        packed_len=prefix + 2 * target,
        metadata={} if deadline_ms is None else {"deadline_ms": deadline_ms},
        sampling=SimpleNamespace(num_step=steps),
    )


def engine(step_tokens=1024, refresh=16):
    fake = engine_module.ContinuousEngine.__new__(engine_module.ContinuousEngine)
    fake.step_tokens = step_tokens
    fake.config = SimpleNamespace(
        max_tokens_per_step=8192,
        max_kv_tokens_per_step=24576,
        prefix_cache_refresh=refresh,
    )
    return fake


def active(fake, target, deadline, step=1):
    return engine_module._Active(
        request=request(target),
        future=None,
        store_offset=0,
        enqueued_at=deadline,
        admitted_at=0.0,
        deadline=deadline,
        step=step,
    )


def test_a_queued_request_is_due_when_it_says_and_at_once_otherwise():
    now = time.perf_counter()
    later = engine_module._Queued(
        request=request(40, deadline_ms=1500), future=None, enqueued_at=now
    )
    soon = engine_module._Queued(request=request(40), future=None, enqueued_at=now)
    past = engine_module._Queued(
        request=request(40, deadline_ms=-5), future=None, enqueued_at=now
    )
    assert later.deadline == pytest.approx(now + 1.5)
    assert soon.deadline == now and past.deadline == now


def test_a_step_takes_the_most_urgent_up_to_the_row_budget():
    fake = engine(step_tokens=200)
    items = [active(fake, 40, deadline) for deadline in (5.0, 1.0, 3.0, 2.0, 4.0)]
    chosen = fake._most_urgent(items)
    assert [item.deadline for item in chosen] == [1.0, 2.0, 3.0]


def test_one_request_larger_than_the_budget_still_runs_alone():
    fake = engine(step_tokens=100)
    chosen = fake._most_urgent([active(fake, 400, 1.0), active(fake, 40, 2.0)])
    assert [item.request.target_len for item in chosen] == [400]


def test_the_first_step_counts_the_prefix():
    fake = engine(step_tokens=300)
    items = [active(fake, 40, deadline, step=0) for deadline in (1.0, 2.0, 3.0)]
    assert len(fake._most_urgent(items)) == 2


def test_the_hard_limits_hold_whatever_the_budget():
    fake = engine(step_tokens=100_000)
    items = [active(fake, 500, float(i), step=0) for i in range(12)]
    assert len(fake._most_urgent(items)) == 7
