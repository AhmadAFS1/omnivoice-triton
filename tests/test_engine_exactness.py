"""Continuous-engine exactness against upstream OmniVoice 0.1.4 on the CPU.

These tests load the real pinned checkpoint in float32 and compare the packed
backbone, the per-request input construction and whole greedy generations with
the unmodified upstream code.  They are skipped unless
``OMNIVOICE_TEST_MODEL_DIR`` points at a local checkpoint directory.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch

pytestmark = pytest.mark.slow

MODEL_DIR = os.environ.get("OMNIVOICE_TEST_MODEL_DIR")
REF_WAV = os.environ.get("OMNIVOICE_TEST_REF_WAV")
REF_TEXT = os.environ.get(
    "OMNIVOICE_TEST_REF_TEXT",
    "I usually enjoy taking a long walk through the park during the",
)


def _skip_without_model():
    if not MODEL_DIR or not Path(MODEL_DIR).is_dir():
        pytest.skip("OMNIVOICE_TEST_MODEL_DIR is not set")
    if not REF_WAV or not Path(REF_WAV).is_file():
        pytest.skip("OMNIVOICE_TEST_REF_WAV is not set")


@pytest.fixture(scope="module")
def model():
    _skip_without_model()
    from omnivoice import OmniVoice

    torch.manual_seed(0)
    loaded = OmniVoice.from_pretrained(MODEL_DIR, device_map="cpu", dtype=torch.float32)
    loaded.eval()
    return loaded


@pytest.fixture(scope="module")
def prompt(model):
    import soundfile as sf

    wav, sr = sf.read(REF_WAV, dtype="float32")
    wav = wav[: 4 * sr]
    with torch.inference_mode():
        return model.create_voice_clone_prompt(
            ref_audio=(torch.from_numpy(wav), sr),
            ref_text=REF_TEXT,
            preprocess_prompt=True,
        )


def _sampling(num_step=4, position_temperature=0.0, class_temperature=0.0):
    from omnivoice_triton.engine import SamplingParams

    return SamplingParams(
        num_step=num_step,
        guidance_scale=2.0,
        t_shift=0.1,
        layer_penalty_factor=5.0,
        position_temperature=position_temperature,
        class_temperature=class_temperature,
    )


def _gen_config(num_step=4, position_temperature=0.0):
    from omnivoice import OmniVoiceGenerationConfig

    return OmniVoiceGenerationConfig(
        num_step=num_step,
        guidance_scale=2.0,
        t_shift=0.1,
        layer_penalty_factor=5.0,
        position_temperature=position_temperature,
        class_temperature=0.0,
        denoise=True,
        postprocess_output=False,
    )


TEXTS = ["No one was inside the apartment.", "Hello there, how are you today?"]


def test_schedule_matches_upstream():
    from omnivoice.models.omnivoice import _get_time_steps

    from omnivoice_triton.engine import build_schedule

    for target_len, num_step, t_shift in [
        (49, 4, 0.1),
        (70, 16, 0.1),
        (1, 16, 0.1),
        (300, 32, 0.5),
    ]:
        codebooks = 8
        timesteps = _get_time_steps(
            0.0, 1.0, num_step=num_step + 1, t_shift=t_shift
        ).tolist()
        total = target_len * codebooks
        rem = total
        expected = []
        for step in range(num_step):
            import math

            num = (
                rem
                if step == num_step - 1
                else min(
                    math.ceil(total * (timesteps[step + 1] - timesteps[step])), rem
                )
            )
            expected.append(int(num))
            rem -= int(num)
        got = build_schedule(
            target_len=target_len,
            num_codebooks=codebooks,
            num_step=num_step,
            t_shift=t_shift,
        )
        assert got == expected
        assert sum(got) == total


def test_prepared_inputs_match_upstream(model, prompt):
    from omnivoice_triton.engine import prepare_request

    cfg = _gen_config()
    with torch.inference_mode():
        task = model._preprocess_all(
            text=TEXTS,
            language=["en", "en"],
            voice_clone_prompt=[prompt, prompt],
            preprocess_prompt=True,
            speed=[1.0, 1.0],
        )
        for i, text in enumerate(TEXTS):
            upstream = model._prepare_inference_inputs(
                task.texts[i],
                task.target_lens[i],
                task.ref_texts[i],
                task.ref_audio_tokens[i],
                task.langs[i],
                task.instructs[i],
                cfg.denoise,
            )
            prepared = prepare_request(
                model,
                request_id=f"r{i}",
                text=text,
                language="en",
                instruct=None,
                voice_clone_prompt=prompt,
                sampling=_sampling(),
                denoise=True,
                speed=1.0,
            )
            assert prepared.target_len == task.target_lens[i]
            assert torch.equal(prepared.cond_ids, upstream["input_ids"][0].cpu())
            assert torch.equal(prepared.audio_mask, upstream["audio_mask"][0].cpu())
            assert prepared.ref_len == prompt.ref_audio_tokens.shape[-1]


def test_packed_forward_matches_padded_forward(model, prompt):
    from omnivoice_triton.engine import prepare_request
    from omnivoice_triton.engine.attention import PaddedSdpaAttention
    from omnivoice_triton.engine.packed_forward import PackedBackbone

    reqs = [
        prepare_request(
            model,
            request_id=f"r{i}",
            text=t,
            language="en",
            instruct=None,
            voice_clone_prompt=prompt,
            sampling=_sampling(),
            denoise=True,
            speed=1.0,
        )
        for i, t in enumerate(TEXTS)
    ]
    backbone = PackedBackbone(model, attention=PaddedSdpaAttention())
    # Packed row: cond_0, uncond_0, cond_1, uncond_1
    ids, masks, positions, lengths = [], [], [], []
    for r in reqs:
        ids.append(r.cond_ids)
        masks.append(r.audio_mask)
        positions.append(torch.arange(r.cond_len))
        lengths.append(r.cond_len)
        ids.append(r.cond_ids[:, -r.target_len :])
        masks.append(r.audio_mask[-r.target_len :])
        positions.append(torch.arange(r.target_len))
        lengths.append(r.target_len)
    cu = torch.tensor([0] + torch.tensor(lengths).cumsum(0).tolist(), dtype=torch.int32)
    with torch.inference_mode():
        packed = backbone.forward(
            torch.cat(ids, 1), torch.cat(masks), torch.cat(positions), cu, max(lengths)
        )
        # Upstream padded batch exactly as _generate_iterative builds it.
        b = len(reqs)
        max_len = max(r.cond_len for r in reqs)
        batch_ids = torch.full(
            (2 * b, 8, max_len), model.config.audio_mask_id, dtype=torch.long
        )
        batch_mask = torch.zeros((2 * b, max_len), dtype=torch.bool)
        attn = torch.zeros((2 * b, 1, max_len, max_len), dtype=torch.bool)
        for i, r in enumerate(reqs):
            c, u = r.cond_len, r.target_len
            batch_ids[i, :, :c] = r.cond_ids
            batch_mask[i, :c] = r.audio_mask
            attn[i, :, :c, :c] = True
            batch_ids[b + i, :, :u] = r.cond_ids[:, -u:]
            batch_mask[b + i, :u] = r.audio_mask[-u:]
            attn[b + i, :, :u, :u] = True
            for row in (i, b + i):
                real = c if row == i else u
                diag = torch.arange(real, max_len)
                attn[row, :, diag, diag] = True
        upstream = model(
            input_ids=batch_ids, audio_mask=batch_mask, attention_mask=attn
        ).logits  # [2B, C, S, V]
    start = 0
    for i, r in enumerate(reqs):
        c, u = r.cond_len, r.target_len
        got_c = packed[start : start + c].permute(1, 0, 2)
        exp_c = upstream[i, :, :c]
        assert torch.allclose(got_c, exp_c, atol=2e-3, rtol=1e-3), (
            (got_c - exp_c).abs().max()
        )
        start += c
        got_u = packed[start : start + u].permute(1, 0, 2)
        exp_u = upstream[b + i, :, :u]
        assert torch.allclose(got_u, exp_u, atol=2e-3, rtol=1e-3), (
            (got_u - exp_u).abs().max()
        )
        start += u


def _run_engine(
    model, prompt, texts, *, stagger: bool, num_step=4, prefix_cache_refresh=0
):
    from omnivoice_triton.engine import prepare_request
    from omnivoice_triton.engine.engine import ContinuousEngine, EngineConfig

    engine = ContinuousEngine(
        model,
        EngineConfig(
            max_tokens_per_step=2048,
            max_active=8,
            max_sequence_len=512,
            cuda_graphs=False,
            attention="sdpa_padded",
            store_tokens=4096,
            decode_batch_size=1,
            postprocess_workers=1,
            prefix_cache_refresh=prefix_cache_refresh,
        ),
    )
    reqs = [
        prepare_request(
            model,
            request_id=f"r{i}",
            text=t,
            language="en",
            instruct=None,
            voice_clone_prompt=prompt,
            sampling=_sampling(num_step=num_step),
            denoise=True,
            speed=1.0,
            postprocess_mode="off",
        )
        for i, t in enumerate(texts)
    ]
    futures = []
    if stagger:
        futures.append(engine.submit(reqs[0]))
        engine.step()
        for r in reqs[1:]:
            futures.append(engine.submit(r))
    else:
        futures = [engine.submit(r) for r in reqs]
    while engine.has_work():
        engine.step()
    results = [f.result(timeout=120) for f in futures]
    # Recover the generated tokens from the finished store regions is not possible
    # after release; instead compare decoded audio and re-run the token path below.
    engine.close()
    return reqs, results


def _upstream_tokens(model, prompt, texts, num_step=4):
    cfg = _gen_config(num_step=num_step)
    with torch.inference_mode():
        task = model._preprocess_all(
            text=texts,
            language=["en"] * len(texts),
            voice_clone_prompt=[prompt] * len(texts),
            preprocess_prompt=True,
            speed=[1.0] * len(texts),
        )
        toks = model._generate_iterative(task, cfg)
        audios = [
            model._decode_and_post_process(t, task.ref_rms[i], cfg)
            for i, t in enumerate(toks)
        ]
    return toks, audios


def test_engine_greedy_matches_upstream_tokens(model, prompt, monkeypatch):
    """Greedy decoding through the engine reproduces upstream tokens exactly."""
    from omnivoice_triton.engine import engine as engine_module

    captured: dict[str, list[torch.Tensor]] = {}
    original = engine_module.decode_tokens

    def spy(model_, tokens, *, max_batch_size):
        captured.setdefault("tokens", []).extend(t.clone() for t in tokens)
        return original(model_, tokens, max_batch_size=max_batch_size)

    monkeypatch.setattr(engine_module, "decode_tokens", spy)
    expected_tokens, expected_audio = _upstream_tokens(model, prompt, TEXTS)

    for stagger in (False, True):
        captured.clear()
        reqs, results = _run_engine(model, prompt, TEXTS, stagger=stagger)
        got = captured["tokens"]
        assert len(got) == len(expected_tokens)
        # Finished order may differ; match by target length then content.
        by_len = {t.shape[-1]: t for t in expected_tokens}
        for g in got:
            e = by_len[g.shape[-1]]
            mismatch = int((g != e).sum())
            assert mismatch == 0, (
                f"stagger={stagger}: {mismatch} token mismatches of {e.numel()}"
            )
        for r, res in zip(reqs, results):
            exp = next(
                a
                for a, t in zip(expected_audio, expected_tokens)
                if t.shape[-1] == r.target_len
            )
            assert res.audio.shape == exp.shape
            assert torch.allclose(
                torch.from_numpy(res.audio), torch.from_numpy(exp), atol=1e-4
            )


def test_engine_prefix_cache_refresh_every_step_is_exact(model, prompt, monkeypatch):
    """With the prefix recomputed every step the K/V store path reproduces upstream."""
    from omnivoice_triton.engine import engine as engine_module

    captured: dict[str, list[torch.Tensor]] = {}
    original = engine_module.decode_tokens

    def spy(model_, tokens, *, max_batch_size):
        captured.setdefault("tokens", []).extend(t.clone() for t in tokens)
        return original(model_, tokens, max_batch_size=max_batch_size)

    monkeypatch.setattr(engine_module, "decode_tokens", spy)
    expected_tokens, _ = _upstream_tokens(model, prompt, TEXTS)
    by_len = {t.shape[-1]: t for t in expected_tokens}
    _run_engine(model, prompt, TEXTS, stagger=True, prefix_cache_refresh=1)
    assert len(captured["tokens"]) == len(expected_tokens)
    for g in captured["tokens"]:
        assert int((g != by_len[g.shape[-1]]).sum()) == 0


def test_engine_prefix_cache_reuse_runs_and_decodes(model, prompt):
    """Reusing cached prefix K/V for three of four steps yields complete audio."""
    reqs, results = _run_engine(
        model, prompt, TEXTS, stagger=True, prefix_cache_refresh=4
    )
    for r, res in zip(reqs, results):
        assert res.audio.ndim == 1 and res.audio.size > 0
        assert torch.isfinite(torch.from_numpy(res.audio)).all()
        assert res.target_tokens == r.target_len
