"""Packed (row-free) OmniVoice forward over the Qwen3 backbone.

All sequences of a step are concatenated along one token axis; GEMMs run on
exactly the real tokens and attention is confined to each sequence by
``cu_seqlens``.  The layer math mirrors transformers 5.x ``Qwen3DecoderLayer``
(per-head q/k RMSNorm, RoPE, GQA attention, SwiGLU MLP) using the loaded
model's own parameters, so no weights are copied.

Optionally every layer's keys/values are written to a persistent store and the
attention keys/values are gathered back from it (``KVPlan``).  A request whose
prefix rows are not in the packed row still attends to its cached prefix
keys/values; with the prefix recomputed every step the result is identical to
the plain forward.
"""

from __future__ import annotations

import logging
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

import torch

from omnivoice_triton.engine.attention import VarlenAttention
from omnivoice_triton.engine.kernels import TORCH_OPS, FusedOps

logger = logging.getLogger(__name__)


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """transformers Qwen3RMSNorm: float32 statistics, weight applied in input dtype."""
    input_dtype = x.dtype
    h = x.to(torch.float32)
    variance = h.pow(2).mean(-1, keepdim=True)
    h = h * torch.rsqrt(variance + eps)
    return weight * h.to(input_dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def apply_rotary(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
):
    """RoPE on ``[T, heads, head_dim]`` tensors with ``[T, head_dim]`` tables."""
    cos = cos[:, None, :]
    sin = sin[:, None, :]
    return (q * cos) + (_rotate_half(q) * sin), (k * cos) + (_rotate_half(k) * sin)


def _norm_eps(module: Any, default: float) -> float:
    return float(getattr(module, "variance_epsilon", getattr(module, "eps", default)))


@dataclass
class KVPlan:
    """Key/value store traffic for one step.

    ``write_idx`` maps every packed row to its store slot; ``gather_idx`` lists
    the slots that form the attention keys/values, sequence by sequence, with
    ``cu_seqlens_k`` delimiting them.
    """

    k_store: torch.Tensor  # [layers, slots, kv_heads, head_dim]
    v_store: torch.Tensor
    write_idx: torch.Tensor  # [Q_total] int64
    gather_idx: torch.Tensor  # [KV_total] int64
    cu_seqlens_k: torch.Tensor  # [S + 1] int32
    max_seqlen_k: int


class PackedBackbone:
    """Run the OmniVoice transformer on one packed token row."""

    def __init__(
        self,
        model: Any,
        *,
        attention: VarlenAttention,
        projections: Any | None = None,
        ops: FusedOps | None = None,
    ) -> None:
        self.model = model
        self.projections = projections
        self.ops = ops or TORCH_OPS
        llm = model.llm
        self.layers = list(llm.layers)
        self.final_norm = llm.norm
        self.rotary = llm.rotary_emb
        self.embed_tokens = model.get_input_embeddings()
        self.audio_embeddings = model.audio_embeddings
        self.codebook_offsets = model.codebook_layer_offsets
        self.audio_heads = model.audio_heads
        attn = self.layers[0].self_attn
        self.num_heads = int(attn.config.num_attention_heads)
        self.num_kv_heads = int(attn.config.num_key_value_heads)
        self.head_dim = int(attn.head_dim)
        self.scaling = float(attn.scaling)
        self.eps = float(llm.config.rms_norm_eps)
        self.num_codebooks = int(model.config.num_audio_codebook)
        self.vocab_size = int(model.config.audio_vocab_size)
        self.attention = attention

    @property
    def device(self) -> torch.device:
        return self.audio_heads.weight.device

    @property
    def dtype(self) -> torch.dtype:
        return self.audio_heads.weight.dtype

    def embed(self, ids: torch.Tensor, audio_mask: torch.Tensor) -> torch.Tensor:
        """Upstream ``_prepare_embed_inputs`` for a packed ``[C, T]`` block."""
        text = self.embed_tokens(ids[0])
        shifted = ids * audio_mask[None, :].to(ids.dtype) + self.codebook_offsets.view(
            -1, 1
        )
        audio = self.audio_embeddings(shifted).sum(dim=0)
        return torch.where(audio_mask[:, None], audio, text)

    def forward(
        self,
        ids: torch.Tensor,
        audio_mask: torch.Tensor,
        positions: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        kv: KVPlan | None = None,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return audio logits ``[T, C, V]`` for a packed row (into ``out`` if set)."""
        ops = self.ops
        hidden = self.embed(ids, audio_mask)
        total = hidden.shape[0]
        cos, sin = self.rotary(hidden, positions.view(1, -1))
        cos = cos[0]
        sin = sin[0]
        nh, nkv, hd = self.num_heads, self.num_kv_heads, self.head_dim
        if kv is None:
            cu_k, max_k = cu_seqlens, max_seqlen
        else:
            cu_k, max_k = kv.cu_seqlens_k, kv.max_seqlen_k

        plan = self.projections.layers if self.projections is not None else None
        first = self.layers[0]
        # ``hidden`` is the residual stream; ``x`` the normalised layer input.
        x = ops.rms_norm(
            hidden,
            first.input_layernorm.weight,
            _norm_eps(first.input_layernorm, self.eps),
        )
        last_index = len(self.layers) - 1
        for index, layer in enumerate(self.layers):
            attn = layer.self_attn
            if plan is not None:
                proj = plan[index]
                qkv = proj.qkv(x)
                q = qkv[:, : nh * hd].view(total, nh, hd)
                k = qkv[:, nh * hd : (nh + nkv) * hd].view(total, nkv, hd)
                v = qkv[:, (nh + nkv) * hd :].view(total, nkv, hd)
            else:
                q = attn.q_proj(x).view(total, nh, hd)
                k = attn.k_proj(x).view(total, nkv, hd)
                v = attn.v_proj(x).view(total, nkv, hd)
            q = ops.rms_norm(q, attn.q_norm.weight, _norm_eps(attn.q_norm, self.eps))
            k = ops.rms_norm(k, attn.k_norm.weight, _norm_eps(attn.k_norm, self.eps))
            q = ops.rope(q, cos, sin)
            k = ops.rope(k, cos, sin)
            if kv is not None:
                kv.k_store[index].index_copy_(0, kv.write_idx, k)
                kv.v_store[index].index_copy_(0, kv.write_idx, v)
                k = kv.k_store[index][kv.gather_idx]
                v = kv.v_store[index][kv.gather_idx]
            o = self.attention(
                q.contiguous(),
                k.contiguous(),
                v.contiguous(),
                cu_seqlens,
                cu_k,
                max_seqlen,
                max_k,
                self.scaling,
            )
            o = o.reshape(total, nh * hd)
            attn_out = proj.o(o) if plan is not None else attn.o_proj(o)
            post = layer.post_attention_layernorm
            x, hidden = ops.add_rms_norm(
                attn_out, hidden, post.weight, _norm_eps(post, self.eps)
            )
            mlp = layer.mlp
            if plan is not None:
                gate_up = proj.gate_up(x)
                inter = gate_up.shape[-1] // 2
                mlp_out = proj.down(ops.swiglu(gate_up[:, :inter], gate_up[:, inter:]))
            else:
                mlp_out = mlp.down_proj(ops.swiglu(mlp.gate_proj(x), mlp.up_proj(x)))
            if index < last_index:
                nxt = self.layers[index + 1].input_layernorm
                x, hidden = ops.add_rms_norm(
                    mlp_out, hidden, nxt.weight, _norm_eps(nxt, self.eps)
                )
            else:
                x, hidden = ops.add_rms_norm(
                    mlp_out,
                    hidden,
                    self.final_norm.weight,
                    _norm_eps(self.final_norm, self.eps),
                )
        if out is not None:
            flat = out.view(total, self.num_codebooks * self.vocab_size)
            if self.projections is not None and self.projections.fp8:
                flat.copy_(self.projections.audio_heads(x))
            else:
                torch.matmul(x, self.audio_heads.weight.t(), out=flat)
            return out
        if self.projections is not None:
            logits = self.projections.audio_heads(x)
        else:
            logits = self.audio_heads(x)
        return logits.view(total, self.num_codebooks, self.vocab_size)


class StoreGatherForward:
    """Gather a packed row from the token store and run the backbone.

    With CUDA Graphs enabled, one graph is captured per (query bucket, kv bucket)
    pair; the store buffers are static, so the gathers are inside the graph and
    a replay only needs the small index, position and boundary vectors copied in.
    """

    def __init__(
        self,
        backbone: PackedBackbone,
        *,
        store_ids: torch.Tensor,
        store_audio_mask: torch.Tensor,
        max_sequences: int,
        max_seqlen: int,
        cuda_graphs: bool,
        k_store: torch.Tensor | None = None,
        v_store: torch.Tensor | None = None,
        max_bucket: int = 0,
        pad_slot: int = 0,
    ) -> None:
        self.backbone = backbone
        # Capture warm-ups gather from and park their K/V in this slot, which no
        # live request owns, so capturing never touches a request's cached prefix.
        self.pad_slot = int(pad_slot)
        # One output buffer shared by every captured graph: each graph writes its
        # logits into a prefix of it, so graphs do not each pin a private copy.
        self._out: torch.Tensor | None = None
        if cuda_graphs and backbone.device.type == "cuda" and max_bucket > 0:
            self._out = torch.empty(
                (int(max_bucket), backbone.num_codebooks, backbone.vocab_size),
                dtype=backbone.dtype,
                device=backbone.device,
            )
        self.store_ids = store_ids
        self.store_audio_mask = store_audio_mask
        self.k_store = k_store
        self.v_store = v_store
        self.max_sequences = int(max_sequences)
        self.max_seqlen = int(max_seqlen)
        self.cuda_graphs = bool(cuda_graphs) and backbone.device.type == "cuda"
        self._graphs: OrderedDict[tuple[int, int], dict[str, Any]] = OrderedDict()
        # Replays are sequential on one thread, so every bucket's graph can share
        # one memory pool: the pool holds the largest bucket's activations once
        # instead of one private copy per bucket.
        self._pool = torch.cuda.graph_pool_handle() if self.cuda_graphs else None
        self.captures = 0
        self.replays = 0
        self.eager_calls = 0

    @property
    def uses_kv_store(self) -> bool:
        return self.k_store is not None

    def _eager(
        self,
        gather_idx,
        positions,
        cu_seqlens,
        max_seqlen,
        kv_write=None,
        kv_gather=None,
        cu_k=None,
        max_k=0,
    ):
        ids = self.store_ids[:, gather_idx]
        mask = self.store_audio_mask[gather_idx]
        kv = None
        if self.uses_kv_store:
            kv = KVPlan(self.k_store, self.v_store, kv_write, kv_gather, cu_k, max_k)
        out = self._out[: gather_idx.shape[0]] if self._out is not None else None
        return self.backbone.forward(
            ids, mask, positions, cu_seqlens, max_seqlen, kv, out
        )

    def capture(self, q_bucket: int, kv_bucket: int = 0) -> None:
        """Capture the graph for one bucket pair (call from the GPU owner thread)."""
        key = (int(q_bucket), int(kv_bucket) if self.uses_kv_store else 0)
        if not self.cuda_graphs or key in self._graphs:
            return
        device = self.backbone.device
        gather = torch.full((q_bucket,), self.pad_slot, dtype=torch.long, device=device)
        max_seqlen = min(q_bucket, self.max_seqlen)
        kv_rows = kv_bucket if self.uses_kv_store else q_bucket
        max_k = min(kv_rows, self.max_seqlen)
        # Split the dummy rows into sequences no longer than max_seqlen so every
        # row is computed (rows past max_seqlen would hold uninitialised memory).
        count = max(1, -(-max(q_bucket, kv_rows) // self.max_seqlen))
        count = min(count, self.max_sequences)
        cu = torch.full(
            (self.max_sequences + 1,), q_bucket, dtype=torch.int32, device=device
        )
        cu[: count + 1] = torch.linspace(0, q_bucket, count + 1).round().to(torch.int32)
        positions = torch.cat(
            [
                torch.arange(int(e - b), device=device)
                for b, e in zip(cu[:count].tolist(), cu[1 : count + 1].tolist())
            ]
        )
        kv_write = kv_gather = cu_k = None
        if self.uses_kv_store:
            kv_write = torch.full(
                (q_bucket,), self.pad_slot, dtype=torch.long, device=device
            )
            kv_gather = torch.full(
                (kv_bucket,), self.pad_slot, dtype=torch.long, device=device
            )
            cu_k = torch.full(
                (self.max_sequences + 1,), kv_bucket, dtype=torch.int32, device=device
            )
            cu_k[: count + 1] = (
                torch.linspace(0, kv_bucket, count + 1).round().to(torch.int32)
            )
        torch.cuda.synchronize()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):
                self._eager(
                    gather, positions, cu, max_seqlen, kv_write, kv_gather, cu_k, max_k
                )
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(
            graph, pool=self._pool, capture_error_mode="thread_local"
        ):
            output = self._eager(
                gather, positions, cu, max_seqlen, kv_write, kv_gather, cu_k, max_k
            )
        self._graphs[key] = {
            "graph": graph,
            "gather": gather,
            "positions": positions,
            "cu_seqlens": cu,
            "kv_write": kv_write,
            "kv_gather": kv_gather,
            "cu_k": cu_k,
            "output": output,
        }
        self.captures += 1
        logger.info(
            "Captured packed CUDA Graph q_bucket=%d kv_bucket=%d", key[0], key[1]
        )

    def __call__(
        self,
        gather_idx,
        positions,
        cu_seqlens,
        max_seqlen: int,
        bucket: int,
        *,
        kv_write=None,
        kv_gather=None,
        cu_k=None,
        max_k: int = 0,
        kv_bucket: int = 0,
    ):
        key = (int(bucket), int(kv_bucket) if self.uses_kv_store else 0)
        if self.cuda_graphs and key not in self._graphs:
            self.capture(*key)
        entry = self._graphs.get(key)
        static_ok = (
            entry is not None
            and gather_idx.shape[0] == bucket
            and (not self.uses_kv_store or kv_gather.shape[0] == kv_bucket)
        )
        if not static_ok:
            self.eager_calls += 1
            return self._eager(
                gather_idx,
                positions,
                cu_seqlens,
                max_seqlen,
                kv_write,
                kv_gather,
                cu_k,
                max_k,
            )
        entry["gather"].copy_(gather_idx)
        entry["positions"].copy_(positions)
        entry["cu_seqlens"].copy_(cu_seqlens)
        if self.uses_kv_store:
            entry["kv_write"].copy_(kv_write)
            entry["kv_gather"].copy_(kv_gather)
            entry["cu_k"].copy_(cu_k)
        entry["graph"].replay()
        self.replays += 1
        return entry["output"]

    def metrics(self) -> dict[str, Any]:
        return {
            "cuda_graphs": self.cuda_graphs,
            "captured_buckets": sorted(self._graphs),
            "captures": self.captures,
            "replays": self.replays,
            "eager_calls": self.eager_calls,
            "kv_store": self.uses_kv_store,
        }

    def clear(self) -> None:
        self._graphs.clear()
