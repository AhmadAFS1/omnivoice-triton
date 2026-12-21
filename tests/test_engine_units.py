"""CPU unit tests for the continuous engine's sampler, attention and allocator."""

from __future__ import annotations

import math

import torch

from omnivoice_triton.engine.attention import (
    BlockDiagonalSdpaAttention,
    PaddedSdpaAttention,
)
from omnivoice_triton.engine.engine import _FreeList
from omnivoice_triton.engine.requests import build_schedule
from omnivoice_triton.engine.sampler import step_update


def _upstream_item_step(
    c_logits, u_logits, tokens, k, *, guidance, penalty, pos_temp, mask_id
):
    """Upstream 0.1.4 per-item update (class_temperature=0) for one request."""
    import torch.nn.functional as F

    c = F.log_softmax(c_logits, dim=-1)
    if guidance != 0:
        u = F.log_softmax(u_logits, dim=-1)
        lp = torch.log_softmax(c + guidance * (c - u), dim=-1)
    else:
        lp = c
    lp[..., mask_id] = -float("inf")
    pred = lp.argmax(dim=-1)
    scores = lp.max(dim=-1)[0]
    layer_ids = torch.arange(c_logits.shape[1]).view(1, -1, 1)
    scores = scores - layer_ids * penalty
    assert pos_temp == 0.0
    sample = tokens.clone()
    scores.masked_fill_(sample != mask_id, -float("inf"))
    _, idx = torch.topk(scores.flatten(), k)
    flat = sample.flatten()
    flat[idx] = pred.flatten()[idx]
    return flat.view_as(sample)


def test_step_update_matches_upstream_per_item_greedy():
    torch.manual_seed(3)
    mask_id = 9
    vocab, codebooks = 10, 3
    lens = [5, 2, 7]
    n, t_max = len(lens), max(lens)
    c_logits = torch.randn(n, codebooks, t_max, vocab)
    u_logits = torch.randn(n, codebooks, t_max, vocab)
    tokens = torch.full((n, codebooks, t_max), mask_id, dtype=torch.long)
    # Partially unmask some slots already.
    tokens[0, 0, 1] = 4
    tokens[2, 1, 3] = 2
    valid = torch.zeros(n, t_max, dtype=torch.bool)
    for i, length in enumerate(lens):
        valid[i, :length] = True
    counts = torch.tensor([3, 1, 6])
    guidance = torch.tensor([2.0, 0.0, 1.5])
    penalty = torch.tensor([5.0, 5.0, 0.5])
    zeros = torch.zeros(n)
    update = step_update(
        cond_logits=c_logits,
        uncond_logits=u_logits,
        current_tokens=tokens,
        valid=valid,
        unmask_counts=counts,
        guidance_scale=guidance,
        class_temperature=zeros,
        position_temperature=zeros,
        layer_penalty_factor=penalty,
        mask_id=mask_id,
    )
    for i, length in enumerate(lens):
        expected = _upstream_item_step(
            c_logits[i : i + 1, :, :length],
            u_logits[i : i + 1, :, :length],
            tokens[i : i + 1, :, :length],
            int(counts[i]),
            guidance=float(guidance[i]),
            penalty=float(penalty[i]),
            pos_temp=0.0,
            mask_id=mask_id,
        )
        assert torch.equal(update.new_tokens[i, :, :length], expected[0])
        assert int(update.selected[i].sum()) == int(counts[i])
        assert not update.selected[i, :, length:].any()


def test_step_update_with_position_noise_respects_counts_and_masks():
    torch.manual_seed(5)
    mask_id = 9
    n, codebooks, t_max, vocab = 2, 3, 6, 10
    c_logits = torch.randn(n, codebooks, t_max, vocab)
    u_logits = torch.randn(n, codebooks, t_max, vocab)
    tokens = torch.full((n, codebooks, t_max), mask_id, dtype=torch.long)
    tokens[1, :, 0] = 1
    valid = torch.tensor([[True] * 6, [True] * 4 + [False] * 2])
    update = step_update(
        cond_logits=c_logits,
        uncond_logits=u_logits,
        current_tokens=tokens,
        valid=valid,
        unmask_counts=torch.tensor([4, 2]),
        guidance_scale=torch.tensor([2.0, 2.0]),
        class_temperature=torch.tensor([0.0, 0.7]),
        position_temperature=torch.tensor([5.0, 5.0]),
        layer_penalty_factor=torch.tensor([5.0, 5.0]),
        mask_id=mask_id,
    )
    assert update.selected.sum(dim=(1, 2)).tolist() == [4, 2]
    assert not update.selected[1, :, 0].any()
    assert not update.selected[1, :, 4:].any()
    assert (update.new_tokens[update.selected] != mask_id).all()
    kept = ~update.selected
    assert torch.equal(update.new_tokens[kept], tokens[kept])


def test_block_diagonal_attention_matches_padded():
    torch.manual_seed(1)
    heads, kv_heads, dim = 4, 2, 16
    lengths = [3, 0, 7, 1]
    total = sum(lengths)
    cu = torch.tensor([0] + torch.tensor(lengths).cumsum(0).tolist(), dtype=torch.int32)
    q = torch.randn(total, heads, dim)
    k = torch.randn(total, kv_heads, dim)
    v = torch.randn(total, kv_heads, dim)
    a = PaddedSdpaAttention()(q, k, v, cu, cu, max(lengths), max(lengths), dim**-0.5)
    b = BlockDiagonalSdpaAttention()(
        q, k, v, cu, cu, max(lengths), max(lengths), dim**-0.5
    )
    assert torch.allclose(a, b, atol=1e-5)
    # No token may see another sequence: perturb sequence 2 and check sequence 0.
    q2 = q.clone()
    q2[3:10] += 10
    a2 = PaddedSdpaAttention()(q2, k, v, cu, cu, max(lengths), max(lengths), dim**-0.5)
    assert torch.allclose(a[:3], a2[:3])
    # Keys longer than queries (cached prefix rows): both backends agree.
    k_lengths = [3 + 4, 0, 7 + 2, 1]
    cu_k = torch.tensor(
        [0] + torch.tensor(k_lengths).cumsum(0).tolist(), dtype=torch.int32
    )
    k2 = torch.randn(sum(k_lengths), kv_heads, dim)
    v2 = torch.randn(sum(k_lengths), kv_heads, dim)
    a3 = PaddedSdpaAttention()(
        q, k2, v2, cu, cu_k, max(lengths), max(k_lengths), dim**-0.5
    )
    b3 = BlockDiagonalSdpaAttention()(
        q, k2, v2, cu, cu_k, max(lengths), max(k_lengths), dim**-0.5
    )
    assert torch.allclose(a3, b3, atol=1e-5)


def test_free_list_allocates_and_merges():
    free = _FreeList(100)
    a = free.allocate(40)
    b = free.allocate(40)
    assert (a, b) == (0, 40)
    assert free.allocate(30) is None
    free.release(a, 40)
    free.release(b, 40)
    assert free.free_tokens == 100
    assert free.allocate(100) == 0


def test_build_schedule_sums_to_total():
    for target_len in (1, 7, 49, 500):
        schedule = build_schedule(
            target_len=target_len, num_codebooks=8, num_step=16, t_shift=0.1
        )
        assert len(schedule) == 16
        assert sum(schedule) == target_len * 8
        assert all(s >= 0 for s in schedule)
        assert math.isfinite(sum(schedule))
